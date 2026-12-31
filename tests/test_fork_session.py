"""Tests for forked sessions (whole-session sidebar fork and message-level before/after forks)."""
from __future__ import annotations

import json
import threading
from pathlib import Path
from urllib.request import Request, urlopen

from fakes import FakeResponses, call, say
from freehand import control, server, session


def _post(port: int, token: str, path: str, body: dict) -> tuple[int, dict]:
    req = Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
        method="POST",
    )
    with urlopen(req, timeout=10) as resp:
        return resp.status, json.loads(resp.read())


def test_fork_from_sidebar_and_message_levels_via_http(tmp_path):
    srv = FakeResponses([
        [say("First answer.")],
        [say("Second answer.")],
    ])
    httpd, hub = server.make_server(tmp_path, 0, host="127.0.0.1")
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        session.save_setting("api_base", srv.url)
        d = session.create(tmp_path, interactive=True)
        c = hub.controller(d.name)
        c.send("first question")
        c.worker.join(10)
        c.send("second question")
        c.worker.join(10)
        assert not c.busy
        session.set_title(d, "Original Chat")
        hub.flag(d.name, "pinned", True)

        # 1. Whole-session fork (Projects sidebar action)
        status, full = _post(port, hub.token, f"/api/sessions/{d.name}/fork", {})
        assert status == 200
        full_dir = session.find(full["id"])
        full_info = session.info(full_dir)
        assert full_info["title"] == "Original Chat (branch)"
        assert full_info["forked_from"] == {"id": d.name, "title": "Original Chat", "turn": None, "mode": "full"}
        assert not full_info.get("pinned")
        assert [e["text"] for e in control.history(full_dir) if e["type"] == "user"] == [
            "first question", "second question",
        ]

        # 2. Message-level fork AFTER message 0 (keeps turn 0 only)
        status, after0 = _post(port, hub.token, f"/api/sessions/{d.name}/fork", {"n": 0, "mode": "after"})
        assert status == 200
        assert "prefill" not in after0
        after_dir = session.find(after0["id"])
        assert [e["text"] for e in control.history(after_dir) if e["type"] == "user"] == ["first question"]
        assert session.info(after_dir)["forked_from"]["turn"] == 0
        assert session.info(after_dir)["forked_from"]["mode"] == "after"

        # 3. Message-level fork BEFORE message 1 (keeps turn 0 and prefills message 1 into composer)
        status, before1 = _post(port, hub.token, f"/api/sessions/{d.name}/fork", {"n": 1, "mode": "before"})
        assert status == 200
        assert before1["prefill"] == {"text": "second question", "pictures": []}
        before_dir = session.find(before1["id"])
        assert [e["text"] for e in control.history(before_dir) if e["type"] == "user"] == ["first question"]

        # Original session is completely untouched
        assert [e["text"] for e in control.history(d) if e["type"] == "user"] == ["first question", "second question"]
    finally:
        for ctrl in hub.controllers.values():
            ctrl.closed = True
        httpd.shutdown()
        httpd.server_close()
        srv.close()


def test_fork_preserves_worktree_metadata_trims_snapshots_and_repairs_open_calls(tmp_path):
    project_dir = tmp_path / "repo"
    wt_dir = tmp_path / "repo-wt"
    project_dir.mkdir()
    wt_dir.mkdir()
    d = session.create(
        wt_dir,
        interactive=True,
        worktree={"project": str(project_dir), "branch": "feat/test", "base": "main"},
    )
    # Seed two messages with snapshots and an open/unanswered tool call in transcript
    (d / "messages.json").write_text(json.dumps([
        {"items": 0, "commit": "aaa111", "text": "turn 0", "time": 100.0},
        {"items": 2, "commit": "bbb222", "text": "turn 1", "time": 200.0},
    ]), encoding="utf-8")
    (d / "snapshots.json").write_text(json.dumps([
        {"commit": "aaa111", "label": "turn 0"},
        {"commit": "bbb222", "label": "turn 1"},
    ]), encoding="utf-8")
    (d / "transcript.json").write_text(json.dumps({"items": [
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "turn 0"}]},
        {"type": "function_call", "call_id": "open_c1", "name": "bash", "arguments": '{"command": "ls"}'},
    ]}), encoding="utf-8")

    forked = session.fork(
        d,
        items=[
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "turn 0"}]},
            {"type": "function_call", "call_id": "open_c1", "name": "bash", "arguments": '{"command": "ls"}'},
        ],
        messages=[{"items": 0, "commit": "aaa111", "text": "turn 0", "time": 100.0}],
        rewind_users=1,
        interactive=True,
        web=True,
        trim_snapshots=True,
    )

    info = session.info(forked)
    assert info["worktree"] == {"branch": "feat/test", "base": "main"}
    assert session.project_path(info) == str(project_dir.resolve())
    # Trimmed snapshots.json dropped turn 1's commit
    snaps = json.loads((forked / "snapshots.json").read_text(encoding="utf-8"))
    assert [s["commit"] for s in snaps] == ["aaa111"]
    # Open tool call was repaired with a paired tool_result
    transcript = json.loads((forked / "transcript.json").read_text(encoding="utf-8"))["items"]
    assert any(it.get("type") == "function_call_output" and it.get("call_id") == "open_c1" for it in transcript)
    # Forked session surfaces at the top (asked >= forked_at > old message timestamp 100.0)
    assert info["asked"] > 1000.0


def test_fork_of_subagent_becomes_standalone_interactive_session(tmp_path):
    parent = session.create(tmp_path, interactive=True)
    child = session.create(
        tmp_path,
        interactive=False,
        subagent={"parent_id": parent.name, "root_id": parent.name, "depth": 1, "task": "explore"},
    )
    (child / "prompt.md").write_text(
        "Base prompt\n\n" + session.SUBAGENT_SELF_PROMPT_NOTE + "\n",
        encoding="utf-8",
    )
    (child / "transcript.json").write_text(json.dumps({"items": [
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "explore"}]},
    ]}), encoding="utf-8")

    forked = session.fork(child, interactive=True, web=True)
    info = session.info(forked)
    assert info["interactive"] is True
    assert info.get("subagent") is None
    prompt_text = (forked / "prompt.md").read_text(encoding="utf-8")
    assert session.SUBAGENT_SELF_PROMPT_NOTE not in prompt_text
    assert "Base prompt" in prompt_text


def test_sidebar_fork_succeeds_while_source_session_is_busy(tmp_path):
    started = threading.Event()
    release = threading.Event()

    def slow(_body):
        started.set()
        release.wait(10)
        return [say("Eventually done.")]

    srv = FakeResponses([
        [call("bash", 1, command="echo ready")],
        [say("First done.")],
        slow,
    ])
    try:
        session.save_setting("api_base", srv.url)
        d = session.create(tmp_path, interactive=True)
        c = control.Controller(d, tmp_path)
        try:
            c.send("first")
            c.worker.join(10)
            c.send("second slow")
            assert started.wait(5)
            assert c.busy

            # Whole-session sidebar fork succeeds while source is busy
            res = c.fork(None)
            forked_dir = res["path"]
            assert forked_dir != d
            assert (forked_dir / "transcript.json").is_file()
            assert session.info(forked_dir)["meta"]["status"] == "idle"
        finally:
            release.set()
            c.worker.join(10)
            c.closed = True
    finally:
        srv.close()


def test_web_ui_includes_fork_actions_in_sidebar_messages_and_commands():
    app_js = (Path(server.__file__).parent / "web" / "app.js").read_text(encoding="utf-8")
    assert '["Fork session", () => forkSession(id)]' in app_js
    assert '"Fork from before this message"' in app_js
    assert '"Fork from here"' in app_js
    assert '["/fork", "copy this conversation into a new session"' in app_js
    assert "fork" in server.PAGE_COMMANDS
