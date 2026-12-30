"""Subagent spawning, recursive parent-child tracking, and live tree snapshots.

Every subagent is a regular FreeHand session directory whose ``session.json`` stores ``subagent`` lineage
metadata (``parent_id``, ``root_id``, ``depth``) and whose parent records its child ID in
``.state/subagents.json``. Subagents run through the same Controller class as root sessions, so the web
interface streams and navigates them identically.
"""
from __future__ import annotations

from copy import deepcopy
import json
import threading
import time
from pathlib import Path
from typing import Any, Callable

from freehand import connections, prompts, session
from freehand.runtime import osutil, providers
from freehand.runtime.agent import Cancelled

DEFAULT_MAX_DEPTH = 5
DEFAULT_WAIT_TIMEOUT_S = 300
MAX_WAIT_TIMEOUT_S = 3600
NOTIFY_THROTTLE_S = 0.35
ERROR_STATUSES = frozenset(("error", "failed", "stopped_usage_limit", "stopped_refusal", "context_full"))

SPECS: list[dict[str, Any]] = [
    {
        "type": "function",
        "name": "spawn_subagent",
        "strict": False,
        "description": (
            "Spawn a child FreeHand agent session to work on a focused task. The child has its own context, "
            "tracks any subagents it spawns, and runs in parallel unless wait=true. Returns the child's "
            "session id and status (plus its final reply and subagent tree when wait=true)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "task": {"type": "string", "description": "Clear, self-contained instructions for the subagent."},
                "title": {"type": "string", "description": "Optional short label shown in the UI (up to 80 chars)."},
                "wait": {
                    "type": "boolean",
                    "description": "If true, block until the subagent finishes and return its reply (default false).",
                },
                "model": {"type": "string", "description": "Optional model id override; defaults to parent's model."},
                "reasoning_effort": {
                    "type": "string",
                    "description": "Optional reasoning effort override for the subagent.",
                },
                "cwd": {
                    "type": "string",
                    "description": "Optional working directory override (must exist); defaults to parent's workdir.",
                },
                "max_turns": {
                    "type": "integer",
                    "description": "Optional maximum model turns before stopping.",
                },
                "prompt_preset": {
                    "type": "string",
                    "enum": list(prompts.PRESET_ORDER),
                    "description": (
                        "Optional built-in system prompt preset for the subagent; defaults to inheriting the "
                        "parent's prompt."
                    ),
                },
                "system_prompt": {
                    "type": "string",
                    "description": (
                        "Optional custom system prompt for the subagent (FreeHand's runtime instructions are "
                        "preserved automatically if {transcript_path} is omitted). When neither prompt_preset nor "
                        "system_prompt is provided, the subagent inherits the parent's prompt and may tailor its "
                        "own prompt with set_system_prompt."
                    ),
                },
            },
            "required": ["task"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "list_subagents",
        "strict": False,
        "description": (
            "List subagents spawned by this session with their live status, current activity, last-turn preview, "
            "and (by default) their own spawned subagents recursively."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "include_descendants": {
                    "type": "boolean",
                    "description": "Include nested subagents spawned by children (default true).",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "wait_subagent",
        "strict": False,
        "description": (
            "Wait for a descendant subagent to finish (or until timeout_s elapses) and return its status, "
            "last-turn preview, reply, and any subagents it spawned."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "id": {"type": "string", "description": "Session id of the descendant subagent."},
                "timeout_s": {
                    "type": "integer",
                    "description": f"Maximum seconds to wait (default {DEFAULT_WAIT_TIMEOUT_S}, max {MAX_WAIT_TIMEOUT_S}).",
                },
            },
            "required": ["id"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "stop_subagent",
        "strict": False,
        "description": "Stop a running descendant subagent (and optionally its own running descendants).",
        "parameters": {
            "type": "object",
            "properties": {
                "id": {"type": "string", "description": "Session id of the descendant subagent to stop."},
                "include_descendants": {
                    "type": "boolean",
                    "description": "Also stop running subagents spawned under it (default true).",
                },
            },
            "required": ["id"],
            "additionalProperties": False,
        },
    },
]

SET_SYSTEM_PROMPT_SPEC: dict[str, Any] = {
    "type": "function",
    "name": "set_system_prompt",
    "strict": False,
    "description": (
        "Assign yourself a system prompt better suited to your assigned task. Call this at the start of a "
        "subagent run when a different built-in preset (coding, creative, research) or custom role/task "
        "instructions will improve how you approach the work. Takes effect immediately on your next model turn "
        "and preserves FreeHand's framework and tool instructions automatically unless you include {transcript_path}."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "preset": {
                "type": "string",
                "enum": list(prompts.PRESET_ORDER),
                "description": (
                    "Optional built-in preset to adopt directly, or to use as the base when paired with "
                    "system_prompt."
                ),
            },
            "system_prompt": {
                "type": "string",
                "description": (
                    "Optional custom system prompt tailored to your assigned task (role, domain expertise, "
                    "methodology, constraints, output format)."
                ),
            },
            "reason": {
                "type": "string",
                "description": "Optional short note explaining why this prompt fits the assigned task.",
            },
        },
        "additionalProperties": False,
    },
}

CORE_TOOL_NAMES = frozenset(spec["name"] for spec in SPECS)
TOOL_NAMES = CORE_TOOL_NAMES | frozenset((SET_SYSTEM_PROMPT_SPEC["name"],))

INHERITED_CONFIG_KEYS = (
    "provider",
    "model",
    "api_base",
    "auth",
    "api_key_env",
    "reasoning_effort",
    "gateway",
    "accounts",
    "connection_id",
    "context_window",
    "max_output_tokens",
    "image_max_bytes",
    "request_extra",
    "model_options",
    "model_defaults",
    "service_tier",
    "project_instructions",
    "progress_updates",
    "reasoning_summary",
    "bash_timeout_s",
    "shell_environment_policy",
    "retry_budget_s",
    "request_max_retries",
    "stream_max_retries",
    "stream_idle_timeout_ms",
    "subagent_max_depth",
    "subagent_self_prompt",
    "pricing_per_token",
)


def _session_dir(sid: str) -> Path | None:
    if not sid or "/" in sid or sid in (".", ".."):
        return None
    d = session.sessions_dir() / sid
    return d if (d / "session.json").is_file() else None


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(osutil.read_text(path))
    except (FileNotFoundError, ValueError, OSError):
        return {}
    return data if isinstance(data, dict) else {}


def _locked(d: Path) -> bool:
    if not osutil.can_lock():
        return False
    try:
        with session.session_lock_path(d).open("r") as stream:
            try:
                osutil.lock(stream, exclusive=False, blocking=False)
                osutil.unlock(stream)
            except BlockingIOError:
                return True
    except OSError:
        pass
    return False


def _last_assistant_reply(d: Path, limit: int = 8000) -> str:
    """Read the last completed assistant message from the session's journal for wait_subagent results."""
    path = d / "log" / "journal.jsonl"
    try:
        with path.open("rb") as stream:
            size = stream.seek(0, 2)
            start = max(0, size - 512 * 1024)
            stream.seek(start)
            raw = stream.read(512 * 1024)
    except OSError:
        return ""
    lines = raw.splitlines()
    if start > 0 and lines:
        lines = lines[1:]
    for line in reversed(lines):
        if not line.strip():
            continue
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if isinstance(ev, dict) and ev.get("kind") == "assistant":
            text = str(ev.get("text") or "").strip()
            if text:
                return text if len(text) <= limit else text[:limit] + f"\n… [{len(text) - limit:,} more chars]"
    return ""


def _clip_text(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + "…"


def _last_error_summary(d: Path, meta: dict[str, Any], status: str, limit: int = 1000) -> str:
    """Read the failure summary for an errored or stopped subagent from its journal, workbench marker, or meta."""
    if status not in ERROR_STATUSES:
        return ""
    journal_summary = ""
    journal_ts = 0.0
    path = d / "log" / "journal.jsonl"
    start = 0
    try:
        with path.open("rb") as stream:
            size = stream.seek(0, 2)
            start = max(0, size - 256 * 1024)
            stream.seek(start)
            raw = stream.read(256 * 1024)
    except OSError:
        raw = b""
    lines = raw.splitlines()
    if start > 0 and lines:
        lines = lines[1:]
    for line in reversed(lines):
        if not line.strip():
            continue
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if not isinstance(ev, dict):
            continue
        kind = ev.get("kind")
        if kind in ("turn_end", "finish"):
            if str(ev.get("status") or "") in ERROR_STATUSES:
                summary = str(ev.get("summary") or "").strip()
                if summary:
                    journal_summary = summary
                    ts = ev.get("ts")
                    journal_ts = float(ts) if isinstance(ts, (int, float)) else 0.0
            break
    workbench = _read_json(d / ".state" / "workbench.json")
    wb_summary = ""
    wb_time = 0.0
    if str(workbench.get("outcome") or "") in ERROR_STATUSES:
        wb_summary = str(workbench.get("summary") or "").strip()
        ts = workbench.get("time")
        wb_time = float(ts) if isinstance(ts, (int, float)) else 0.0
    # Prefer the fuller journal entry when both describe the same failure; prefer workbench.json when an
    # un-journaled controller exception happened after an earlier journaled error.
    if journal_summary and wb_summary:
        if wb_time > journal_ts + 0.05 and not journal_summary.startswith(wb_summary):
            return _clip_text(wb_summary, limit)
        return _clip_text(journal_summary, limit)
    if journal_summary:
        return _clip_text(journal_summary, limit)
    if wb_summary:
        return _clip_text(wb_summary, limit)
    meta_summary = str(meta.get("finish_summary") or "").strip()
    return _clip_text(meta_summary, limit) if meta_summary else ""


def _parse_args(name: str, args: Any) -> dict[str, Any]:
    if not isinstance(args, dict):
        raise ValueError(f"{name}: arguments must be a JSON object")
    return args


def _validate_model_id(model: str | None) -> str | None:
    if model is None:
        return None
    if any(ord(c) < 32 or ord(c) == 127 for c in model):
        raise ValueError("Each model ID must be a single line without control characters.")
    if not model.strip():
        return None
    try:
        return connections.clean_models([model])[0]
    except Exception as exc:  # noqa: BLE001 -- normalize model validation errors to ValueError
        raise ValueError(str(exc)) from None


def _child_config(parent_cfg: dict[str, Any], cwd: Path, *, model: str | None = None,
                  reasoning_effort: str | None = None, max_turns: int | None = None) -> dict[str, Any]:
    # Start from non-provider session defaults, then restore only the parent's connection/model settings so global
    # settings edits made after the parent started cannot leak into a child on another connection.
    cfg = session.new_config(cwd, interactive=False)
    for key in (*session.CONNECTION_SETTINGS, "accounts", "model_defaults", "connection_id", "pricing_per_token"):
        cfg.pop(key, None)
    for key in INHERITED_CONFIG_KEYS:
        if key in parent_cfg:
            cfg[key] = deepcopy(parent_cfg[key])
    prov = providers.get(cfg.get("provider") or providers.RESPONSES)
    cfg.setdefault("provider", prov.name)
    if prov.api_base:
        cfg.setdefault("api_base", prov.api_base)
    cfg.setdefault("auth", "auto")
    cfg.setdefault("api_key_env", None)
    cfg.setdefault("reasoning_effort", session.DEFAULT_CONFIG["reasoning_effort"])
    cfg.setdefault("model", session.DEFAULT_MODELS.get(prov.name))
    cfg["max_turns"] = max_turns

    parent_model = cfg.get("model")
    switching_model = bool(model) and model != parent_model
    if switching_model:
        # Drop parent-model-specific pricing and window overrides before resolving the child model's own metadata.
        cfg.pop("pricing_per_token", None)
        cfg.pop("context_window", None)
        gw = cfg.get("gateway")
        if isinstance(gw, dict) and gw.get("api_base"):
            cfg.update(session.gateway_route(model, gw))
        # Call model_changes while cfg["model"] is still parent_model so switching away from a "persistent" model
        # refits effort instead of hitting model_changes()'s same-model keep-persistent guard.
        cfg.update(session.model_changes(cfg, model))
        cfg["model"] = model
        if (cfg.get("provider") != providers.RESPONSES
                and not ((cfg.get("model_options") or {}).get(model) or {}).get("service_tier")):
            cfg.pop("service_tier", None)
        if not cfg.get("context_window") and not (cfg.get("provider") == providers.COPILOT and model == "auto"):
            cfg["context_window"] = session.context_window(model)

    offered = session.model_efforts(cfg, cfg.get("model"))
    if reasoning_effort:
        if not offered:
            raise ValueError(f"reasoning_effort cannot be set for {cfg.get('model')}")
        if reasoning_effort not in offered:
            raise ValueError(
                f"reasoning_effort {reasoning_effort!r} is not supported for {cfg.get('model')}; "
                f"supported: {', '.join(offered)}"
            )
        cfg["reasoning_effort"] = reasoning_effort
    elif cfg.get("reasoning_effort") != "persistent" or (switching_model and "persistent" not in offered):
        cfg["reasoning_effort"] = session.fit_effort(cfg.get("reasoning_effort"), offered)

    cfg["api_key_env"] = providers.key_env(cfg, providers.get(cfg.get("provider")))
    return cfg


class SubagentHost:
    """Shared registry and coordinator for subagents spawned within one server or terminal process."""

    def __init__(self, get_controller: Callable[[str], Any], controllers: dict[str, Any], *,
                 web: bool = False) -> None:
        self._get_controller = get_controller
        self._controllers = controllers
        self.web = web
        self._lock = threading.Lock()
        self._last_notify: dict[str, float] = {}

    def is_descendant(self, ancestor_id: str, candidate_id: str) -> bool:
        if not ancestor_id or not candidate_id or ancestor_id == candidate_id:
            return False
        cur = candidate_id
        seen = {cur}
        for _ in range(64):
            d = _session_dir(cur)
            if d is None:
                return False
            meta = session.subagent_meta(d)
            if not meta:
                return False
            pid = str(meta.get("parent_id") or "")
            if pid == ancestor_id:
                return True
            if not pid or pid in seen:
                return False
            seen.add(pid)
            cur = pid
        return False

    def _max_depth(self, cfg: dict[str, Any]) -> int | None:
        if "subagent_max_depth" not in cfg:
            return DEFAULT_MAX_DEPTH
        raw = cfg.get("subagent_max_depth")
        if raw is None:
            return None
        if isinstance(raw, int) and raw >= 1:
            return raw
        return DEFAULT_MAX_DEPTH

    def spawn(self, parent_dir: Path, parent_cwd: Path, *, task: str, title: str | None = None,
              model: str | None = None, reasoning_effort: str | None = None, cwd: str | None = None,
              max_turns: int | None = None, prompt_preset: str | None = None,
              system_prompt: str | None = None, wait: bool = False,
              check_cancel: Callable[[], None] | None = None) -> dict[str, Any]:
        parent_cfg = _read_json(parent_dir / "config.json")
        parent_info = _read_json(parent_dir / "session.json")
        parent_meta = session.subagent_meta(parent_dir)
        depth = (int(parent_meta.get("depth") or 0) if parent_meta else 0) + 1
        root_id = str(parent_meta.get("root_id") or parent_dir.name) if parent_meta else parent_dir.name
        cap = self._max_depth(parent_cfg)
        if cap is not None and depth > cap:
            raise ValueError(f"maximum subagent depth ({cap}) reached")

        child_cwd = parent_cwd
        if cwd:
            candidate = Path(cwd).expanduser()
            if not candidate.is_absolute():
                candidate = parent_cwd / candidate
            candidate = candidate.resolve()
            if not candidate.is_dir():
                raise ValueError(f"subagent cwd does not exist or is not a directory: {candidate}")
            child_cwd = candidate

        clean_model = _validate_model_id(model)
        child_cfg = _child_config(
            parent_cfg,
            child_cwd,
            model=clean_model,
            reasoning_effort=reasoning_effort,
            max_turns=max_turns,
        )
        project = session.project_path(parent_info) is not None
        explicit_prompt = prompt_preset is not None or system_prompt is not None
        if explicit_prompt:
            child_prompt_text, child_effective = prompts.compose_subagent_prompt(
                preset=prompt_preset, custom=system_prompt, default_path=session.PROMPT,
            )
            child_preset = child_effective if child_effective in prompts.PRESET_ORDER else None
            child_custom = child_prompt_text
        else:
            parent_prompt = session.base_prompt(parent_dir) if (parent_dir / "prompt.md").is_file() else None
            raw_preset = parent_info.get("prompt_preset")
            child_preset = raw_preset if raw_preset in prompts.PRESET_ORDER else None
            child_custom = parent_prompt if parent_prompt and parent_prompt.strip() else None
        subagent_info = {
            "parent_id": parent_dir.name,
            "root_id": root_id,
            "depth": depth,
            "task": task[:400],
            "created_at": time.time(),
            "prompt_source": "parent" if explicit_prompt else "inherited",
        }
        child_dir = session.create(
            child_cwd,
            interactive=False,
            config=child_cfg,
            project=project,
            web=self.web,
            subagent=subagent_info,
            prompt_preset=child_preset,
            system_prompt=child_custom,
        )
        chosen_title = session.clean_title(title) if title else session.clip_title(task.splitlines()[0].strip(), 60)
        if chosen_title:
            session.set_title(child_dir, chosen_title)
        session.record_subagent(parent_dir, child_dir.name)

        child = self._get_controller(child_dir.name)
        child.send(task)
        self.notify_ancestors(child_dir.name, force=True)

        if wait:
            return self.wait(parent_dir, child_dir.name, check_cancel=check_cancel, cancel_on_parent_cancel=True)

        cfg = child.agent.cfg
        child_header = _read_json(child_dir / "session.json")
        eff_preset = str(child_header.get("prompt_preset") or prompts.DEFAULT_PRESET)
        return {
            "id": child_dir.name,
            "title": chosen_title,
            "status": "running",
            "busy": True,
            "parent_id": parent_dir.name,
            "root_id": root_id,
            "depth": depth,
            "model": cfg.get("model"),
            "reasoning_effort": cfg.get("reasoning_effort"),
            "cwd": str(child_cwd),
            "prompt_preset": eff_preset,
            "prompt_label": prompts.label(eff_preset),
            "prompt_source": subagent_info["prompt_source"],
        }

    def set_system_prompt(self, session_dir: Path, *, preset: str | None = None,
                          system_prompt: str | None = None, reason: str | None = None,
                          reload_prompt: Callable[[], None] | None = None) -> dict[str, Any]:
        """Allow a subagent session to adopt a task-preferential system prompt live."""
        meta = session.subagent_meta(session_dir)
        if not meta:
            raise ValueError("set_system_prompt is only available to subagent sessions")
        cfg = _read_json(session_dir / "config.json")
        if cfg.get("subagent_self_prompt", True) is False:
            raise ValueError("subagent_self_prompt is disabled for this session")
        resolved_text, effective_preset = prompts.compose_subagent_prompt(
            preset=preset, custom=system_prompt, default_path=session.PROMPT,
        )
        clean_reason = session.clean_preview(reason, 240) if isinstance(reason, str) and reason.strip() else None
        header = _read_json(session_dir / "session.json")
        try:
            existing_raw = (session_dir / "prompt.md").read_text(encoding="utf-8")
        except OSError:
            existing_raw = ""
        use_web = self.web or session.DISPLAY_NOTE in existing_raw
        session.update_prompt(
            session_dir,
            resolved_text,
            effective_preset,
            web=use_web,
            interactive=bool(header.get("interactive")),
            include_self_prompt_note=False,
            prompt_source="self",
            prompt_reason=clean_reason,
        )
        ctl = self._controllers.get(session_dir.name)
        if ctl is not None:
            ctl.agent.reload_prompt()
            ctl.emit({"type": "flags", "state": ctl.state()})
        elif reload_prompt is not None:
            reload_prompt()
        self.notify_ancestors(session_dir.name, force=True)
        return {
            "id": session_dir.name,
            "prompt_preset": effective_preset,
            "prompt_label": prompts.label(effective_preset),
            "prompt_source": "self",
            "reason": clean_reason or "",
            "applied": True,
            "chars": len(resolved_text),
        }

    def wait(self, parent_dir: Path, child_id: str, *, timeout_s: int = DEFAULT_WAIT_TIMEOUT_S,
             check_cancel: Callable[[], None] | None = None,
             cancel_on_parent_cancel: bool = False) -> dict[str, Any]:
        if not self.is_descendant(parent_dir.name, child_id):
            raise ValueError(f"subagent {child_id!r} is not a descendant of this session")
        timeout = max(1, min(int(timeout_s), MAX_WAIT_TIMEOUT_S))
        child = self._get_controller(child_id)
        deadline = time.monotonic() + timeout
        timed_out = False
        while True:
            if check_cancel is not None:
                try:
                    check_cancel()
                except Cancelled:
                    if cancel_on_parent_cancel:
                        child.interrupt()
                    raise
            worker = child.worker
            if not child.busy and not child.elsewhere and (worker is None or not worker.is_alive()):
                break
            if time.monotonic() >= deadline:
                timed_out = True
                break
            time.sleep(0.05)

        node = self.node(child_id, include_descendants=True) or {"id": child_id}
        d = _session_dir(child_id)
        reply = _last_assistant_reply(d) if d else ""
        return {
            **node,
            "timed_out": timed_out,
            "reply": reply,
        }

    def stop(self, parent_dir: Path, child_id: str, *, include_descendants: bool = True,
             allow_self: bool = False) -> dict[str, Any]:
        if not (allow_self and child_id == parent_dir.name) and not self.is_descendant(parent_dir.name, child_id):
            raise ValueError(f"subagent {child_id!r} is not a descendant of this session")
        stopped: list[str] = []
        self._stop_recursive(child_id, include_descendants=include_descendants, stopped=stopped, seen=set())
        self.notify_ancestors(child_id, force=True)
        return {"stopped": stopped, "id": child_id}

    def _stop_recursive(self, sid: str, *, include_descendants: bool, stopped: list[str], seen: set[str]) -> None:
        if sid in seen:
            return
        seen.add(sid)
        d = _session_dir(sid)
        if include_descendants and d is not None:
            for cid in session.subagent_ids(d):
                self._stop_recursive(cid, include_descendants=True, stopped=stopped, seen=seen)
        c = self._controllers.get(sid)
        if c is not None and c.busy:
            c.interrupt()
            stopped.append(sid)

    def _status_of(self, sid: str, d: Path, c: Any) -> tuple[bool, str, dict[str, Any]]:
        meta = (c.agent.meta if c is not None else None) or _read_json(d / ".state" / "meta.json")
        busy = bool((c and (c.busy or c.elsewhere)) or (not c and _locked(d)))
        ended = _read_json(d / ".state" / "workbench.json")
        outcome = str(ended.get("outcome") or "")
        status = "running" if busy else (outcome or str(meta.get("status") or "idle"))
        if not busy and status == "running":
            status = "interrupted"
        return busy, status, meta

    def counts(self, sid: str, *, direct: list[str] | None = None) -> dict[str, int]:
        """Compact recursive counts for a session's descendants: direct, total, running, failed."""
        if direct is None:
            d = _session_dir(sid)
            if d is None:
                return {"direct": 0, "total": 0, "running": 0, "failed": 0}
            direct = session.subagent_ids(d)
        if not direct:
            return {"direct": 0, "total": 0, "running": 0, "failed": 0}
        total = running = failed = 0
        seen = {sid}
        stack = list(direct)
        while stack:
            cid = stack.pop()
            if cid in seen:
                continue
            seen.add(cid)
            cd = _session_dir(cid)
            if cd is None:
                continue
            total += 1
            busy, status, _ = self._status_of(cid, cd, self._controllers.get(cid))
            if busy:
                running += 1
            elif status in ERROR_STATUSES or status == "interrupted":
                failed += 1
            stack.extend(session.subagent_ids(cd))
        return {"direct": len(direct), "total": total, "running": running, "failed": failed}

    @staticmethod
    def _usage_of(meta: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
        input_tokens = int(meta.get("input_tokens") or 0)
        cached_tokens = int(meta.get("cached_tokens") or 0)
        cache_write_tokens = int(meta.get("cache_write_tokens") or 0)
        output_tokens = int(meta.get("output_tokens") or 0)
        reasoning_tokens = int(meta.get("reasoning_tokens") or 0)
        context_tokens = int(meta.get("last_context_tokens") or 0)
        context_cached_tokens = min(int(meta.get("last_cached_tokens") or 0), context_tokens)
        context_cache_write_tokens = min(
            int(meta.get("last_cache_write_tokens") or 0),
            max(context_tokens - context_cached_tokens, 0),
        )
        context_window = cfg.get("context_window")
        cost_known = bool(meta.get("cost_known", True))
        cost_usd = float(meta.get("cost_usd") or 0.0) if cost_known else 0.0
        plan = str(meta.get("auth") or "") == "chatgpt"
        return {
            "input_tokens": input_tokens,
            "cached_tokens": cached_tokens,
            "cache_write_tokens": cache_write_tokens,
            "output_tokens": output_tokens,
            "reasoning_tokens": reasoning_tokens,
            "context_tokens": context_tokens,
            "context_cached_tokens": context_cached_tokens,
            "context_cache_write_tokens": context_cache_write_tokens,
            "context_window": context_window,
            "cost_usd": cost_usd,
            "cost_known": cost_known,
            "any_priced": cost_known and input_tokens > 0,
            "plan": plan,
            "model_calls": int(meta.get("model_calls") or 0),
        }

    def usage(self, sid: str, *, include_breakdown: bool = False) -> dict[str, Any]:
        """Recursive usage and cost rollup for *sid* and all of its descendants."""
        def blank() -> dict[str, Any]:
            return {
                "input_tokens": 0,
                "cached_tokens": 0,
                "cache_write_tokens": 0,
                "output_tokens": 0,
                "reasoning_tokens": 0,
                "context_tokens": 0,
                "context_cached_tokens": 0,
                "context_cache_write_tokens": 0,
                "context_window": None,
                "cost_usd": 0.0,
                "cost_known": True,
                "any_priced": False,
                "plan": False,
                "model_calls": 0,
            }

        d = _session_dir(sid)
        if d is None:
            empty = blank()
            out: dict[str, Any] = {
                "self": empty,
                "subagents": {**blank(), "count": 0, "running": 0},
                "total": blank(),
            }
            if include_breakdown:
                out["agents"] = []
            return out

        c = self._controllers.get(sid)
        cfg = (c.agent.cfg if c is not None else None) or _read_json(d / "config.json")
        _, _, self_meta = self._status_of(sid, d, c)
        self_u = self._usage_of(self_meta, cfg)

        sub = {**blank(), "count": 0, "running": 0}
        agents: list[dict[str, Any]] = []
        seen = {sid}

        def walk(parent_dir: Path, depth: int) -> None:
            for cid in session.subagent_ids(parent_dir):
                if cid in seen:
                    continue
                seen.add(cid)
                cd = _session_dir(cid)
                if cd is None:
                    continue
                cc = self._controllers.get(cid)
                ccfg = (cc.agent.cfg if cc is not None else None) or _read_json(cd / "config.json")
                busy, status, cmeta = self._status_of(cid, cd, cc)
                cu = self._usage_of(cmeta, ccfg)
                sub["count"] += 1
                if busy:
                    sub["running"] += 1
                sub["input_tokens"] += cu["input_tokens"]
                sub["cached_tokens"] += cu["cached_tokens"]
                sub["cache_write_tokens"] += cu["cache_write_tokens"]
                sub["output_tokens"] += cu["output_tokens"]
                sub["reasoning_tokens"] += cu["reasoning_tokens"]
                sub["context_tokens"] += cu["context_tokens"]
                sub["context_cached_tokens"] += cu["context_cached_tokens"]
                sub["context_cache_write_tokens"] += cu["context_cache_write_tokens"]
                sub["model_calls"] += cu["model_calls"]
                if cu["cost_known"]:
                    sub["cost_usd"] += cu["cost_usd"]
                    if cu["any_priced"]:
                        sub["any_priced"] = True
                elif cu["input_tokens"] > 0:
                    sub["cost_known"] = False
                if cu["plan"]:
                    sub["plan"] = True
                if include_breakdown:
                    header = _read_json(cd / "session.json")
                    agents.append({
                        "id": cid,
                        "title": str(header.get("title") or "") or session.first_user_text(cd) or cid,
                        "depth": depth,
                        "status": status,
                        "busy": busy,
                        "model": ccfg.get("model") or "",
                        "turns": int(cmeta.get("turn") or 0),
                        "input_tokens": cu["input_tokens"],
                        "cached_tokens": cu["cached_tokens"],
                        "cache_write_tokens": cu["cache_write_tokens"],
                        "output_tokens": cu["output_tokens"],
                        "reasoning_tokens": cu["reasoning_tokens"],
                        "context_tokens": cu["context_tokens"],
                        "context_cached_tokens": cu["context_cached_tokens"],
                        "context_cache_write_tokens": cu["context_cache_write_tokens"],
                        "context_window": cu["context_window"],
                        "cost_usd": round(cu["cost_usd"], 6),
                        "cost_known": cu["cost_known"],
                        "plan": cu["plan"],
                        "model_calls": cu["model_calls"],
                    })
                walk(cd, depth + 1)

        walk(d, 1)
        sub["cost_usd"] = round(sub["cost_usd"], 6)
        total = {
            "input_tokens": self_u["input_tokens"] + sub["input_tokens"],
            "cached_tokens": self_u["cached_tokens"] + sub["cached_tokens"],
            "cache_write_tokens": self_u["cache_write_tokens"] + sub["cache_write_tokens"],
            "output_tokens": self_u["output_tokens"] + sub["output_tokens"],
            "reasoning_tokens": self_u["reasoning_tokens"] + sub["reasoning_tokens"],
            "context_tokens": self_u["context_tokens"] + sub["context_tokens"],
            "context_cached_tokens": self_u["context_cached_tokens"] + sub["context_cached_tokens"],
            "context_cache_write_tokens": self_u["context_cache_write_tokens"] + sub["context_cache_write_tokens"],
            "context_window": self_u["context_window"],
            "cost_usd": round(self_u["cost_usd"] + sub["cost_usd"], 6),
            "cost_known": (self_u["cost_known"] or self_u["input_tokens"] == 0) and sub["cost_known"],
            "any_priced": self_u["any_priced"] or sub["any_priced"],
            "plan": self_u["plan"] or sub["plan"],
            "model_calls": self_u["model_calls"] + sub["model_calls"],
        }
        self_u["cost_usd"] = round(self_u["cost_usd"], 6)
        out = {"self": self_u, "subagents": sub, "total": total}
        if include_breakdown:
            out["agents"] = agents
        return out

    def node(self, sid: str, *, include_descendants: bool = True, seen: set[str] | None = None) -> dict[str, Any] | None:
        d = _session_dir(sid)
        if d is None:
            return None
        visited = set() if seen is None else seen
        if sid in visited:
            return None
        visited.add(sid)
        c = self._controllers.get(sid)
        header = _read_json(d / "session.json")
        cfg = (c.agent.cfg if c is not None else None) or _read_json(d / "config.json")
        meta_sub = header.get("subagent") if isinstance(header.get("subagent"), dict) else None
        busy, status, meta = self._status_of(sid, d, c)
        last_turn = c.last_turn_preview() if c is not None else session.last_turn_preview(d)
        children: list[dict[str, Any]] = []
        child_ids = session.subagent_ids(d)
        if include_descendants:
            for cid in child_ids:
                child = self.node(cid, include_descendants=True, seen=visited)
                if child is not None:
                    children.append(child)
        own_usage = self._usage_of(meta, cfg)
        cost = round(own_usage["cost_usd"], 4) if own_usage["cost_known"] else None
        updated = meta.get("updated")
        if updated is None:
            try:
                updated = (d / ".state" / "meta.json").stat().st_mtime
            except OSError:
                try:
                    updated = (d / "session.json").stat().st_mtime
                except OSError:
                    updated = 0.0
        since = (c.asked_at or c.elsewhere_since) if (c is not None and busy) else None
        return {
            "id": sid,
            "title": str(header.get("title") or "") or session.first_user_text(d) or sid,
            "parent_id": str(meta_sub.get("parent_id") or "") if meta_sub else None,
            "root_id": str(meta_sub.get("root_id") or sid) if meta_sub else sid,
            "depth": int(meta_sub.get("depth") or 0) if meta_sub else 0,
            "task": str(meta_sub.get("task") or "") if meta_sub else "",
            "created_at": meta_sub.get("created_at") if meta_sub else None,
            "status": status,
            "busy": busy,
            "error": _last_error_summary(d, meta, status),
            "model": cfg.get("model") or "",
            "reasoning_effort": cfg.get("reasoning_effort") or "",
            "prompt_preset": str(header.get("prompt_preset") or prompts.DEFAULT_PRESET),
            "prompt_label": prompts.label(header.get("prompt_preset")),
            "prompt_source": str(meta_sub.get("prompt_source") or "inherited") if meta_sub else None,
            "prompt_reason": str(meta_sub.get("prompt_reason") or "") if meta_sub else "",
            "turns": int(meta.get("turn") or 0),
            "steps": int(meta.get("model_calls") or 0),
            "commands": int(meta.get("bash_calls") or 0),
            "cost": cost,
            "cost_known": own_usage["cost_known"],
            "input_tokens": own_usage["input_tokens"],
            "cached_tokens": own_usage["cached_tokens"],
            "cache_write_tokens": own_usage["cache_write_tokens"],
            "output_tokens": own_usage["output_tokens"],
            "context_tokens": own_usage["context_tokens"],
            "context_cached_tokens": own_usage["context_cached_tokens"],
            "context_cache_write_tokens": own_usage["context_cache_write_tokens"],
            "context_window": own_usage["context_window"],
            "updated": updated,
            "since": since,
            "doing": c.doing if (c is not None and c.busy) else None,
            "last_turn": last_turn,
            "subagent_counts": self.counts(sid),
            "children": children,
        }

    def tree(self, sid: str) -> dict[str, Any]:
        d = _session_dir(sid)
        if d is None:
            return {"session_id": sid, "root_id": sid, "ancestors": [], "depth": 0, "children": [], "tree": None,
                    "counts": {"direct": 0, "total": 0, "running": 0, "failed": 0}}
        chain = session.ancestors(d)
        root_id = chain[0]["id"] if chain else sid
        root_node = self.node(root_id, include_descendants=True)
        current_node = root_node if root_id == sid else self.node(sid, include_descendants=True)
        return {
            "session_id": sid,
            "root_id": root_id,
            "ancestors": chain,
            "depth": len(chain),
            "children": current_node["children"] if current_node else [],
            "tree": root_node,
            "counts": self.counts(sid),
            "usage": self.usage(sid),
        }

    def notify_ancestors(self, sid: str, *, force: bool = False) -> None:
        now = time.monotonic()
        with self._lock:
            last = self._last_notify.get(sid, 0.0)
            if not force and now - last < NOTIFY_THROTTLE_S:
                return
            self._last_notify[sid] = now
        d = _session_dir(sid)
        if d is None:
            return
        targets = [entry["id"] for entry in session.ancestors(d)]
        # Notify the session itself too when its own direct children changed (e.g. spawn/stop).
        targets.append(sid)
        seen: set[str] = set()
        for aid in targets:
            if aid in seen:
                continue
            seen.add(aid)
            ctl = self._controllers.get(aid)
            if ctl is None:
                continue
            if aid == sid and not force:
                continue
            try:
                ctl.emit({
                    "type": "subagents_changed",
                    "source": sid,
                    "counts": self.counts(aid),
                    "usage": self.usage(aid),
                }, notify_subagents=False)
            except Exception:  # noqa: BLE001 -- notification failure must not break a running turn
                pass


class SubagentTool:
    """Per-session tool adapter attached to ``Agent.subagents``."""

    def __init__(self, session_dir: Path, cwd: Path, host: SubagentHost, *,
                 on_prompt_change: Callable[[], None] | None = None) -> None:
        self.dir = session_dir
        self.cwd = cwd
        self.host = host
        self._on_prompt_change = on_prompt_change
        self._is_subagent = session.subagent_meta(session_dir) is not None

    @property
    def _self_prompt_enabled(self) -> bool:
        if not self._is_subagent:
            return False
        return _read_json(self.dir / "config.json").get("subagent_self_prompt", True) is not False

    @property
    def specs(self) -> list[dict[str, Any]]:
        if self._self_prompt_enabled:
            return [*SPECS, SET_SYSTEM_PROMPT_SPEC]
        return list(SPECS)

    def handles(self, name: str | None) -> bool:
        if name == SET_SYSTEM_PROMPT_SPEC["name"]:
            return self._self_prompt_enabled
        return name in CORE_TOOL_NAMES

    def __call__(self, name: str, args: Any, check_cancel: Callable[[], None] | None = None) -> str:
        try:
            payload = _parse_args(name, args)
            if name == "spawn_subagent":
                task = str(payload.get("task") or "").strip()
                if not task:
                    raise ValueError("spawn_subagent requires a non-empty task")
                raw_max = payload.get("max_turns")
                max_turns = None
                if raw_max is not None:
                    if type(raw_max) is not int or raw_max < 1:
                        raise ValueError("max_turns must be a positive integer")
                    max_turns = raw_max
                title = payload.get("title")
                if title is not None and not isinstance(title, str):
                    raise ValueError("title must be a string")
                model = payload.get("model")
                if model is not None and not isinstance(model, str):
                    raise ValueError("model must be a string")
                effort = payload.get("reasoning_effort")
                if effort is not None and not isinstance(effort, str):
                    raise ValueError("reasoning_effort must be a string")
                cwd = payload.get("cwd")
                if cwd is not None and not isinstance(cwd, str):
                    raise ValueError("cwd must be a string")
                prompt_preset = payload.get("prompt_preset")
                if prompt_preset is not None and not isinstance(prompt_preset, str):
                    raise ValueError("prompt_preset must be a string")
                system_prompt = payload.get("system_prompt")
                if system_prompt is not None and not isinstance(system_prompt, str):
                    raise ValueError("system_prompt must be a string")
                wait = payload.get("wait", False)
                if type(wait) is not bool:
                    raise ValueError("wait must be a boolean")
                result = self.host.spawn(
                    self.dir,
                    self.cwd,
                    task=task,
                    title=title.strip() if isinstance(title, str) and title.strip() else None,
                    model=model,
                    reasoning_effort=effort.strip() if isinstance(effort, str) and effort.strip() else None,
                    cwd=cwd.strip() if isinstance(cwd, str) and cwd.strip() else None,
                    max_turns=max_turns,
                    prompt_preset=(prompt_preset.strip()
                                   if isinstance(prompt_preset, str) and prompt_preset.strip() else None),
                    system_prompt=system_prompt,
                    wait=wait,
                    check_cancel=check_cancel,
                )
            elif name == "set_system_prompt":
                preset = payload.get("preset")
                if preset is not None and not isinstance(preset, str):
                    raise ValueError("preset must be a string")
                system_prompt = payload.get("system_prompt")
                if system_prompt is not None and not isinstance(system_prompt, str):
                    raise ValueError("system_prompt must be a string")
                reason = payload.get("reason")
                if reason is not None and not isinstance(reason, str):
                    raise ValueError("reason must be a string")
                result = self.host.set_system_prompt(
                    self.dir,
                    preset=preset.strip() if isinstance(preset, str) and preset.strip() else None,
                    system_prompt=system_prompt,
                    reason=reason,
                    reload_prompt=self._on_prompt_change,
                )
            elif name == "list_subagents":
                include = payload.get("include_descendants", True)
                if type(include) is not bool:
                    raise ValueError("include_descendants must be a boolean")
                node = self.host.node(self.dir.name, include_descendants=include)
                result = {
                    "session_id": self.dir.name,
                    "subagents": node["children"] if node else [],
                    "counts": self.host.counts(self.dir.name),
                }
            elif name == "wait_subagent":
                cid = str(payload.get("id") or "").strip()
                if not cid:
                    raise ValueError("wait_subagent requires a subagent id")
                raw_timeout = payload.get("timeout_s", DEFAULT_WAIT_TIMEOUT_S)
                if type(raw_timeout) is not int or raw_timeout < 1:
                    raise ValueError("timeout_s must be a positive integer")
                result = self.host.wait(self.dir, cid, timeout_s=raw_timeout, check_cancel=check_cancel)
            elif name == "stop_subagent":
                cid = str(payload.get("id") or "").strip()
                if not cid:
                    raise ValueError("stop_subagent requires a subagent id")
                include = payload.get("include_descendants", True)
                if type(include) is not bool:
                    raise ValueError("include_descendants must be a boolean")
                result = self.host.stop(self.dir, cid, include_descendants=include)
            else:
                raise ValueError(f"unknown subagent tool {name}")
        except Cancelled:
            raise
        except Exception as exc:  # noqa: BLE001 -- return validation/spawn errors cleanly to the model
            return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)
        return json.dumps({"ok": True, **result}, ensure_ascii=False)
