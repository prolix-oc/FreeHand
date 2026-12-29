"""Subagent spawning, recursive tracking, live sync, last-turn previews, and browser navigation; no real APIs."""
from __future__ import annotations

import json
import shutil
import subprocess
import threading
import time
from pathlib import Path

import pytest

from fakes import FakeResponses, call, say
from freehand import control, prompts, server, session, subagents
from freehand.runtime.agent import Agent
from repl_driver import wait_until
import test_web_e2e as e2e
import test_workbench as wb

chrome_page = e2e.chrome_page
client = wb.client


def _last_user_text(body: dict) -> str:
    for item in reversed(body.get("input") or []):
        if item.get("role") == "user":
            content = item.get("content") or ""
            if isinstance(content, list):
                return "".join(str(p.get("text") or "") for p in content if isinstance(p, dict))
            return str(content)
    return ""


def _tool_outputs(body: dict) -> list[dict]:
    out = []
    for item in body.get("input") or []:
        if item.get("type") == "function_call_output":
            try:
                out.append(json.loads(item.get("output") or "{}"))
            except ValueError:
                pass
    return out


def _configure_fake(tmp_path: Path, url: str) -> None:
    session.save_setting("provider", "openai-responses")
    session.save_setting("api_base", url)
    session.save_setting("auth", "none")
    session.save_setting("model", "gpt-5")
    session.save_setting("context_window", 200_000)
    session.save_setting("session_titles", "off")
    session.set_trust(tmp_path, True)


def _create_root(client_obj, title: str = "Root task") -> str:
    status, data = client_obj.request("/api/sessions", {"cwd": str(client_obj.hub.cwd)})
    assert status == 200, data
    sid = data["id"]
    client_obj.request(f"/api/sessions/{sid}/title", {"title": title})
    return sid


def test_runtime_keeps_bash_only_without_subagents_and_registers_when_installed(tmp_path):
    h = tmp_path / "sess"
    h.mkdir()
    (h / "prompt.md").write_text("Intro.\n\nTool: bash.\n", encoding="utf-8")
    (h / "config.json").write_text(json.dumps({"model": "gpt-5", "api_base": "http://127.0.0.1:9"}), encoding="utf-8")

    plain = Agent(h)
    plain.log_to_stderr = False
    plain.start()
    assert [t["name"] for t in plain.tools] == ["bash"]
    assert "Tool: bash." in plain.prompt

    host = subagents.SubagentHost(lambda sid: None, {})
    with_sub = Agent(h)
    with_sub.log_to_stderr = False
    with_sub.subagents = subagents.SubagentTool(h, tmp_path, host)
    with_sub.start()
    names = [t["name"] for t in with_sub.tools]
    assert names == ["bash", "spawn_subagent", "list_subagents", "wait_subagent", "stop_subagent"]
    assert f"Tools: {', '.join(names)}." in with_sub.prompt


def test_recursive_subagent_spawning_tracking_and_tree_api(client, tmp_path):
    # Route each agent by its task prompt so concurrent root -> child -> grandchild calls stay deterministic.
    def respond(body):
        text = _last_user_text(body)
        outputs = _tool_outputs(body)
        if "GRANDCHILD_TASK" in text:
            return [say("Grandchild finished the leaf analysis.")]
        if "CHILD_TASK" in text:
            if not outputs:
                return [call("spawn_subagent", 1, task="GRANDCHILD_TASK", title="Leaf worker", wait=True)]
            return [say(f"Child got grandchild reply: {outputs[-1].get('reply', '')}")]
        if "ROOT_TASK" in text:
            if not outputs:
                return [call("spawn_subagent", 1, task="CHILD_TASK", title="Middle worker", wait=True)]
            if len(outputs) == 1:
                return [call("list_subagents", 2, include_descendants=True)]
            child_total = outputs[-1]["counts"]["total"]
            return [say(f"Root done with {child_total} total subagents.")]
        return [say("Fallback")]

    srv = FakeResponses([respond] * 12)
    try:
        _configure_fake(client.hub.cwd, srv.url)
        root_id = _create_root(client, "Root planner")
        root_ctl = client.hub.controller(root_id)
        events = []
        root_ctl.listeners.append(events.append)

        status, _ = client.request(f"/api/sessions/{root_id}/message", {"text": "ROOT_TASK"})
        assert status == 200
        wait_until(lambda: not root_ctl.busy and root_ctl.agent.meta.get("turn", 0) >= 3, timeout=15)

        st, tree = client.request(f"/api/sessions/{root_id}/subagents")
        assert st == 200, tree
        assert tree["root_id"] == root_id
        assert tree["ancestors"] == []
        assert tree["counts"] == {"direct": 1, "total": 2, "running": 0, "failed": 0}

        child = tree["tree"]["children"][0]
        assert child["title"] == "Middle worker"
        assert child["parent_id"] == root_id
        assert child["root_id"] == root_id
        assert child["depth"] == 1
        assert child["subagent_counts"] == {"direct": 1, "total": 1, "running": 0, "failed": 0}
        assert "Grandchild finished" in child["last_turn"]["text"]

        grandchild = child["children"][0]
        assert grandchild["title"] == "Leaf worker"
        assert grandchild["parent_id"] == child["id"]
        assert grandchild["root_id"] == root_id
        assert grandchild["depth"] == 2
        assert grandchild["last_turn"]["text"] == "Grandchild finished the leaf analysis."

        # Ancestor chain from grandchild points back through child to root.
        st_g, gtree = client.request(f"/api/sessions/{grandchild['id']}/subagents")
        assert st_g == 200
        assert [a["id"] for a in gtree["ancestors"]] == [root_id, child["id"]]
        assert gtree["root_id"] == root_id
        assert gtree["depth"] == 2

        # Parent received live subagents_changed events from descendants.
        assert any(ev.get("type") == "subagents_changed" for ev in events)

        # Subagents stay nested (not duplicated as top-level sidebar conversations) while carrying last_turn.
        st_o, overview = client.request(f"/api/state?cwd={client.hub.cwd}")
        assert st_o == 200
        top_ids = [s["id"] for s in overview["sessions"]]
        assert top_ids == [root_id]
        row = overview["sessions"][0]
        assert row["subagent_counts"] == {"direct": 1, "total": 2, "running": 0, "failed": 0}
        assert "Root done with 2 total subagents." in row["last_turn"]["text"]

        # Activity panel exposes root and subagents with lineage and last-turn preview.
        st_t, tasks = client.request("/api/workbench/tasks")
        assert st_t == 200
        by_id = {r["id"]: r for r in tasks["items"]}
        assert by_id[grandchild["id"]]["parent_title"] == "Middle worker"
        assert by_id[grandchild["id"]]["depth"] == 2
        assert by_id[grandchild["id"]]["last_turn"]["text"] == "Grandchild finished the leaf analysis."
        assert by_id[root_id]["subagent_counts"]["total"] == 2
    finally:
        srv.close()


def test_stop_subagent_stops_descendants_and_enforces_lineage_boundary(client):
    started = threading.Event()
    release = threading.Event()

    def respond(body):
        text = _last_user_text(body)
        if "SLOW_LEAF" in text:
            started.set()
            release.wait(timeout=10)
            return [say("Slow leaf finished.")]
        return [say("Done.")]

    srv = FakeResponses([respond] * 10)
    try:
        _configure_fake(client.hub.cwd, srv.url)
        root_id = _create_root(client, "Root")
        other_id = _create_root(client, "Other")
        root_dir = session.sessions_dir() / root_id
        other_dir = session.sessions_dir() / other_id

        child_a = client.hub.subagents.spawn(root_dir, client.hub.cwd, task="IDLE_A", title="Child A", wait=True)
        child_b = client.hub.subagents.spawn(root_dir, client.hub.cwd, task="SLOW_LEAF", title="Child B", wait=False)
        assert started.wait(timeout=5)
        grandchild = client.hub.subagents.spawn(
            session.sessions_dir() / child_b["id"], client.hub.cwd, task="SLOW_LEAF", title="Grandchild", wait=False
        )
        time.sleep(0.1)

        # Sibling and unrelated root cannot stop or wait on child_b.
        with pytest.raises(ValueError, match="not a descendant"):
            client.hub.subagents.stop(session.sessions_dir() / child_a["id"], child_b["id"])
        with pytest.raises(ValueError, match="not a descendant"):
            client.hub.subagents.wait(other_dir, child_b["id"], timeout_s=1)
        st_bad, _ = client.request(f"/api/sessions/{other_id}/subagents/stop", {"id": child_b["id"]})
        assert st_bad == 400

        # Stopping child_b via root stops both grandchild and child_b recursively.
        st_ok, res = client.request(f"/api/sessions/{root_id}/subagents/stop",
                                    {"id": child_b["id"], "include_descendants": True})
        assert st_ok == 200
        assert set(res["stopped"]) >= {child_b["id"], grandchild["id"]}
        release.set()
        wait_until(lambda: not client.hub.controller(child_b["id"]).busy
                   and not client.hub.controller(grandchild["id"]).busy, timeout=10)
    finally:
        release.set()
        srv.close()


def test_wait_spawn_cancel_stops_child(client):
    started = threading.Event()
    release = threading.Event()

    def respond(body):
        text = _last_user_text(body)
        if "SLOW_CHILD" in text:
            started.set()
            release.wait(timeout=10)
            return [say("Should not finish.")]
        if "WAIT_PARENT" in text:
            return [call("spawn_subagent", 1, task="SLOW_CHILD", title="Slow child", wait=True)]
        return [say("Ok.")]

    srv = FakeResponses([respond] * 6)
    try:
        _configure_fake(client.hub.cwd, srv.url)
        root_id = _create_root(client, "Parent wait cancel")
        root_ctl = client.hub.controller(root_id)
        status, _ = client.request(f"/api/sessions/{root_id}/message", {"text": "WAIT_PARENT"})
        assert status == 200
        assert started.wait(timeout=5)
        wait_until(lambda: bool(session.subagent_ids(root_ctl.dir)), timeout=5)
        child_id = session.subagent_ids(root_ctl.dir)[0]
        child_ctl = client.hub.controller(child_id)

        root_ctl.interrupt()
        wait_until(lambda: child_ctl.stopping or not child_ctl.busy, timeout=5)
        release.set()
        wait_until(lambda: not root_ctl.busy and not child_ctl.busy, timeout=10)
        assert session.last_turn_preview(child_ctl.dir)["status"] == "interrupted"
    finally:
        release.set()
        srv.close()


def test_subagent_max_depth_limit(client):
    srv = FakeResponses([[say("Leaf.")]])
    try:
        _configure_fake(client.hub.cwd, srv.url)
        root_id = _create_root(client, "Shallow root")
        root_dir = session.sessions_dir() / root_id
        cfg_path = root_dir / "config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg["subagent_max_depth"] = 1
        cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

        child = client.hub.subagents.spawn(root_dir, client.hub.cwd, task="LEVEL_1", title="Level 1", wait=True)
        child_tool = subagents.SubagentTool(session.sessions_dir() / child["id"], client.hub.cwd, client.hub.subagents)
        raw = child_tool("spawn_subagent", {"task": "LEVEL_2"})
        parsed = json.loads(raw)
        assert parsed["ok"] is False
        assert "maximum subagent depth (1)" in parsed["error"]
    finally:
        srv.close()


def test_last_turn_preview_states_and_large_journal_tail(tmp_path):
    d = tmp_path / "s"
    (d / "log").mkdir(parents=True)
    (d / ".state").mkdir(parents=True)
    journal = d / "log" / "journal.jsonl"

    assert session.last_turn_preview(d) is None

    # User prompt fallback before assistant replies.
    journal.write_text(json.dumps({"ts": 1, "kind": "user", "text": "<context>env</context>\n\nInspect parser"}) + "\n",
                       encoding="utf-8")
    p = session.last_turn_preview(d)
    assert p["role"] == "user" and p["text"] == "Inspect parser"

    # Tool call preview beats older user message.
    with journal.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": 2, "kind": "tool_call", "tool": "spawn_subagent",
                            "args": json.dumps({"title": "Audit tests"})}) + "\n")
    p = session.last_turn_preview(d)
    assert p["role"] == "tool" and "Audit tests" in p["text"]

    # Large journal (>64 KiB) skips cut first line cleanly and still returns latest assistant reply.
    with journal.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": 3, "kind": "tool_result", "tool": "bash", "result": "x" * 70_000}) + "\n")
        f.write(json.dumps({"ts": 4, "kind": "assistant", "text": "# Summary\n**All checks** passed."}) + "\n")
    p = session.last_turn_preview(d)
    assert p["role"] == "assistant" and p["text"] == "Summary All checks passed."


def test_web_subagents_browser_navigation_and_previews(client, chrome_page):
    def respond(body):
        text = _last_user_text(body)
        outputs = _tool_outputs(body)
        if "UI_LEAF" in text:
            return [say("Leaf preview ready.")]
        if "UI_CHILD" in text:
            if not outputs:
                return [call("spawn_subagent", 1, task="UI_LEAF", title="Leaf Agent", wait=True)]
            return [say("Child preview ready.")]
        if "UI_ROOT" in text:
            if not outputs:
                return [call("spawn_subagent", 1, task="UI_CHILD", title="Child Agent", wait=True)]
            return [say("Root preview ready.")]
        return [say("Ok.")]

    srv = FakeResponses([respond] * 12)
    try:
        _configure_fake(client.hub.cwd, srv.url)
        root_id = _create_root(client, "Root Explorer")
        page = chrome_page
        page.navigate(server.address(client.httpd, client.hub) + "#" + root_id)
        page.wait_for(f"view.session === {json.dumps(root_id)} && Boolean(window.freehandSubagents)")

        status, _ = client.request(f"/api/sessions/{root_id}/message", {"text": "UI_ROOT"})
        assert status == 200
        page.wait_for("document.querySelector('#subagents-btn') && !document.querySelector('#subagents-btn').hidden",
                      timeout=20)
        page.wait_for("document.querySelector('.sub-inline-card .sub-open-btn') !== null", timeout=20)
        page.wait_for("document.querySelector('#sessions .row .preview')?.textContent.includes('Root preview ready')",
                      timeout=20)

        # Open subagents drawer and verify full recursive tree + previews.
        page.eval("document.querySelector('#subagents-btn').click()")
        page.wait_for("document.querySelectorAll('#drawer-body .sub-node').length === 3", timeout=20)
        assert "Leaf preview ready." in page.eval("document.querySelector('#drawer-body').textContent")
        assert "Child preview ready." in page.eval("document.querySelector('#drawer-body').textContent")

        # Navigate into grandchild from the drawer: drawer stays open and header breadcrumb shows Root › Child.
        page.eval("[...document.querySelectorAll('#drawer-body .sub-node')]"
                  ".find(n => n.textContent.includes('Leaf Agent')).click()")
        page.wait_for("document.querySelector('#crumb.subagent-crumbs')?.textContent.includes('Root Explorer')",
                      timeout=20)
        assert "Child Agent" in page.eval("document.querySelector('#crumb.subagent-crumbs').textContent")
        assert page.eval("view.drawer") == "subagents"

        # Returning to root leaves the sidebar tree auto-expanded from visiting Leaf Agent.
        page.eval("document.querySelector('.crumb-link').click()")
        page.wait_for(f"view.session === {json.dumps(root_id)}", timeout=20)
        page.wait_for("document.querySelector('.sub-badge')?.getAttribute('aria-expanded') === 'true'", timeout=20)
        page.wait_for("document.querySelectorAll('.sub-side-tree .sub-node').length === 2", timeout=20)
        assert "Leaf preview ready." in page.eval("document.querySelector('.sub-side-tree').textContent")

        # Toggling collapses and re-expands the nested sidebar tree.
        page.eval("document.querySelector('.sub-badge').click()")
        page.wait_for("document.querySelectorAll('.sub-side-tree .sub-node').length === 0", timeout=20)
        page.eval("document.querySelector('.sub-badge').click()")
        page.wait_for("document.querySelectorAll('.sub-side-tree .sub-node').length === 2", timeout=20)

        # Seed cached context on root so the segmented bar + popover + drawer cache visualization can be asserted.
        root_ctl = client.hub.controller(root_id)
        root_ctl.agent.meta.update({
            "last_context_tokens": 100_000, "last_cached_tokens": 75_000,
            "input_tokens": 120_000, "cached_tokens": 90_000,
        })
        page.eval("openSession(view.session)")
        page.wait_for("document.querySelector('#meter .meter-bar i.cached')?.style.getPropertyValue('--cached') === '37.50'",
                      timeout=20)
        meter_text = page.eval("document.querySelector('#meter').textContent")
        assert "100K / 200K (50%)" in meter_text
        assert "+2 sub" in meter_text
        assert page.eval("document.querySelector('#meter .meter-bar i.fresh').style.getPropertyValue('--fresh')") == "12.50"
        card_text = page.eval("document.querySelector('#meter-card').textContent")
        assert "Cached 75.0K (75%)" in card_text
        assert "Uncached 25.0K" in card_text
        assert "Free 100K" in card_text
        assert "Subagents (2)" in card_text
        assert "Combined total" in card_text
        assert page.eval("document.querySelector('#meter-card .mc-bar i.cached').style.width") == "37.5%"
        assert page.eval("document.querySelector('#meter-card .mc-bar i.fresh').style.width") == "12.5%"

        # Clicking the main meter opens the Context & Usage drawer with cache bar, scope toggle, and agent breakdown.
        page.eval("document.querySelector('#meter').click()")
        page.wait_for("view.drawer === 'context' && document.querySelectorAll('#drawer-body .ctx-agents tbody tr').length === 4",
                      timeout=20)
        ctx_text = page.eval("document.querySelector('#drawer-body').textContent")
        assert "75.0K of 100K cached (75%)" in ctx_text
        assert page.eval("document.querySelector('#drawer-body .ctx-cache-bar i.cached').style.width") == "37.5%"
        assert page.eval("document.querySelector('#drawer-body .ctx-cache-bar i.fresh').style.width") == "12.5%"
        assert "Child Agent" in ctx_text and "Leaf Agent" in ctx_text and "Combined total" in ctx_text
        total_in = page.eval("[...document.querySelectorAll('#drawer-body .ctx-stat')]"
                             ".find(s => s.textContent.includes('Input tokens')).querySelector('b').textContent")
        page.eval("document.querySelector('#drawer-body .seg button[data-scope=\"self\"]').click()")
        self_in = page.eval("[...document.querySelectorAll('#drawer-body .ctx-stat')]"
                            ".find(s => s.textContent.includes('Input tokens')).querySelector('b').textContent")
        assert total_in != self_in
        page.eval("document.querySelector('#drawer-body .seg button[data-scope=\"total\"]').click()")

        # Clicking a subagent row inside the Context & Usage breakdown navigates directly to it.
        page.eval("[...document.querySelectorAll('#drawer-body .ctx-agent-link')]"
                  ".find(b => b.textContent.includes('Child Agent')).click()")
        page.wait_for("document.querySelector('#crumb.subagent-crumbs')?.textContent.includes('Root Explorer')",
                      timeout=20)
        page.eval("document.querySelector('.crumb-link').click()")
        page.wait_for(f"view.session === {json.dumps(root_id)}", timeout=20)

        # Activity panel shows subagent lineage and last-turn preview.
        page.eval("document.querySelector('#inbox').click()")
        page.wait_for("Boolean(document.querySelector('#drawer-body .act-tabs [data-filter=\"all\"]'))", timeout=20)
        page.eval("document.querySelector('#drawer-body .act-tabs [data-filter=\"all\"]').click()")
        page.wait_for("document.querySelector('#drawer-body .act-list')?.textContent.includes('Leaf Agent')", timeout=20)
        act_text = page.eval("document.querySelector('#drawer-body .act-list').textContent")
        assert "Subagent of Child Agent" in act_text
        assert "Leaf preview ready." in act_text
        assert not page.exceptions
    finally:
        srv.close()


def test_subagent_usage_and_cost_rollup(client):
    """Recursive usage/cost rollup aggregates self, child, and grandchild across state, context, and tree APIs."""
    def respond(body):
        text = _last_user_text(body)
        outputs = _tool_outputs(body)
        if "COST_LEAF" in text:
            return [say("Leaf done.")]
        if "COST_CHILD" in text:
            if not outputs:
                return [call("spawn_subagent", 1, task="COST_LEAF", title="Cost Leaf", wait=True)]
            return [say("Child done.")]
        if "COST_ROOT" in text:
            if not outputs:
                return [call("spawn_subagent", 1, task="COST_CHILD", title="Cost Child", wait=True)]
            return [say("Root done.")]
        return [say("Ok.")]

    srv = FakeResponses([respond] * 10)
    try:
        _configure_fake(client.hub.cwd, srv.url)
        root_id = _create_root(client, "Cost Root")
        root_ctl = client.hub.controller(root_id)

        status, _ = client.request(f"/api/sessions/{root_id}/message", {"text": "COST_ROOT"})
        assert status == 200
        wait_until(lambda: not root_ctl.busy and root_ctl.agent.meta.get("turn", 0) >= 2, timeout=15)

        st_tree, tree = client.request(f"/api/sessions/{root_id}/subagents")
        assert st_tree == 200
        child_id = tree["children"][0]["id"]
        leaf_id = tree["children"][0]["children"][0]["id"]

        # Seed distinct token & cost numbers to verify exact recursive summation (including last_cached_tokens).
        for sid, inp, out, cached, ctx, last_cached, cost, known in [
            (root_id, 1000, 200, 300, 1200, 900, 0.10, True),
            (child_id, 2000, 400, 500, 2400, 1800, 0.25, True),
            (leaf_id, 3000, 600, 100, 3600, 600, 0.40, True),
        ]:
            ctl = client.hub.controller(sid)
            ctl.agent.meta.update({
                "input_tokens": inp, "output_tokens": out, "cached_tokens": cached,
                "last_context_tokens": ctx, "last_cached_tokens": last_cached,
                "cost_usd": cost, "cost_known": known,
            })

        state = root_ctl.state()
        assert state["context_cached_tokens"] == 900
        u = state["usage"]
        assert u["self"]["input_tokens"] == 1000
        assert u["self"]["context_cached_tokens"] == 900
        assert u["self"]["cost_usd"] == pytest.approx(0.10)
        assert u["subagents"]["count"] == 2
        assert u["subagents"]["input_tokens"] == 5000
        assert u["subagents"]["output_tokens"] == 1000
        assert u["subagents"]["cached_tokens"] == 600
        assert u["subagents"]["context_cached_tokens"] == 2400
        assert u["subagents"]["cost_usd"] == pytest.approx(0.65)
        assert u["total"]["input_tokens"] == 6000
        assert u["total"]["output_tokens"] == 1200
        assert u["total"]["context_cached_tokens"] == 3300
        assert u["total"]["cost_usd"] == pytest.approx(0.75)
        assert u["total"]["cost_known"] is True

        st_ctx, ctx_payload = client.request(f"/api/sessions/{root_id}/context")
        assert st_ctx == 200
        assert ctx_payload["usage"]["total"]["cost_usd"] == pytest.approx(0.75)
        agent_rows = ctx_payload["usage"]["agents"]
        assert [a["id"] for a in agent_rows] == [child_id, leaf_id]
        assert [a["depth"] for a in agent_rows] == [1, 2]
        assert agent_rows[0]["cost_usd"] == pytest.approx(0.25)
        assert agent_rows[1]["cost_usd"] == pytest.approx(0.40)

        # Unpriced leaf marks rollup as partial (cost_known=False, any_priced=True) while keeping known cost.
        leaf_ctl = client.hub.controller(leaf_id)
        leaf_ctl.agent.meta["cost_known"] = False
        u_partial = root_ctl.state()["usage"]
        assert u_partial["subagents"]["cost_known"] is False
        assert u_partial["subagents"]["any_priced"] is True
        assert u_partial["subagents"]["cost_usd"] == pytest.approx(0.25)
        assert u_partial["total"]["cost_known"] is False
        assert u_partial["total"]["any_priced"] is True
        assert u_partial["total"]["cost_usd"] == pytest.approx(0.35)

        # Workbench usage endpoint flags subagent rows separately for accurate root vs subagent accounting.
        st_wb, wb_usage = client.request("/api/workbench/usage")
        assert st_wb == 200
        by_id = {r["id"]: r for r in wb_usage["items"]}
        assert by_id[root_id]["is_subagent"] is False
        assert by_id[child_id]["is_subagent"] is True
        assert by_id[leaf_id]["is_subagent"] is True
    finally:
        srv.close()


def test_compose_subagent_prompt_presets_tailoring_and_validation():
    text, eff = prompts.compose_subagent_prompt(preset="research")
    assert eff == "research"
    assert text == prompts.RESEARCH_PROMPT

    # Custom role prompt automatically keeps FreeHand's framework and tool contract.
    custom, eff = prompts.compose_subagent_prompt(custom="You are a security auditor focused on auth bugs.")
    assert eff == "custom"
    assert custom.startswith("You are a security auditor focused on auth bugs.\n")
    assert "{transcript_path}" in custom and "{image_part}" in custom
    assert "Tool: bash." in custom
    assert "coding agent" not in custom.lower()

    # Pairing a preset with custom instructions layers the specialization onto the preset.
    layered, eff = prompts.compose_subagent_prompt(preset="creative", custom="Keep dialogue crisp and spare.")
    assert eff == "custom"
    assert "creative writing collaborator" in layered.lower()
    assert "## Task-specific instructions" in layered
    assert "Keep dialogue crisp and spare." in layered

    # Full custom prompt that already names {transcript_path} is kept verbatim without duplicating the suffix.
    full = "Custom agent.\n\nTool: bash.\nContext: {transcript_path} {image_part}\n"
    kept, eff = prompts.compose_subagent_prompt(custom=full)
    assert eff == "custom"
    assert kept == full

    # Matching an exact preset resolves back to that preset ID.
    matched, eff = prompts.compose_subagent_prompt(custom=prompts.CREATIVE_PROMPT)
    assert eff == "creative"
    assert matched == prompts.CREATIVE_PROMPT

    for kwargs in (
        {},
        {"preset": "unknown"},
        {"custom": "   "},
        {"custom": "x" * (prompts.PROMPT_MAX_BYTES + 1)},
    ):
        with pytest.raises(ValueError):
            prompts.compose_subagent_prompt(**kwargs)


def test_set_system_prompt_tool_scoped_to_subagents_and_respects_config(tmp_path):
    root_dir = session.create(tmp_path, interactive=True)
    host = subagents.SubagentHost(lambda sid: None, {})

    root_agent = Agent(root_dir)
    root_agent.log_to_stderr = False
    root_agent.subagents = subagents.SubagentTool(root_dir, tmp_path, host)
    root_agent.start()
    assert [t["name"] for t in root_agent.tools] == [
        "bash", "spawn_subagent", "list_subagents", "wait_subagent", "stop_subagent",
    ]
    assert not root_agent.subagents.handles("set_system_prompt")
    assert session.SUBAGENT_SELF_PROMPT_NOTE not in (root_dir / "prompt.md").read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="only available to subagent"):
        host.set_system_prompt(root_dir, preset="research")

    # Enabled subagent gets set_system_prompt and the initial self-prompting guidance note.
    child_dir = session.create(
        tmp_path,
        interactive=False,
        subagent={"parent_id": root_dir.name, "root_id": root_dir.name, "depth": 1, "prompt_source": "inherited"},
    )
    child_agent = Agent(child_dir)
    child_agent.log_to_stderr = False
    child_agent.subagents = subagents.SubagentTool(
        child_dir, tmp_path, host, on_prompt_change=child_agent.reload_prompt,
    )
    child_agent.start()
    child_tools = [t["name"] for t in child_agent.tools]
    assert child_tools == [
        "bash", "spawn_subagent", "list_subagents", "wait_subagent", "stop_subagent", "set_system_prompt",
    ]
    assert child_agent.subagents.handles("set_system_prompt")
    assert session.SUBAGENT_SELF_PROMPT_NOTE.strip() in child_agent.prompt
    assert f"Tools: {', '.join(child_tools)}." in child_agent.prompt

    # Calling set_system_prompt reloads the live Agent prompt and drops the initial nudge note.
    res = json.loads(child_agent.subagents("set_system_prompt", {
        "system_prompt": "You are a cryptographic protocol verifier.",
        "reason": "Formal verification task",
    }))
    assert res["ok"] is True
    assert res["prompt_preset"] == "custom"
    assert res["prompt_source"] == "self"
    assert "You are a cryptographic protocol verifier." in child_agent.prompt
    assert "coding agent" not in child_agent.prompt.lower()
    assert session.SUBAGENT_SELF_PROMPT_NOTE.strip() not in child_agent.prompt
    assert str(child_dir / "transcript.json") in child_agent.prompt
    assert f"Tools: {', '.join(child_tools)}." in child_agent.prompt

    # Disabled subagent_self_prompt hides the tool, skips the note, and blocks direct calls.
    off_dir = session.create(
        tmp_path,
        interactive=False,
        overrides={"subagent_self_prompt": False},
        subagent={"parent_id": root_dir.name, "root_id": root_dir.name, "depth": 1, "prompt_source": "inherited"},
    )
    off_agent = Agent(off_dir)
    off_agent.log_to_stderr = False
    off_agent.subagents = subagents.SubagentTool(off_dir, tmp_path, host)
    off_agent.start()
    assert "set_system_prompt" not in [t["name"] for t in off_agent.tools]
    assert not off_agent.subagents.handles("set_system_prompt")
    assert session.SUBAGENT_SELF_PROMPT_NOTE not in (off_dir / "prompt.md").read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="disabled"):
        host.set_system_prompt(off_dir, preset="research")


def test_subagent_self_assigns_task_prompt_live_and_propagates_to_ui_and_grandchildren(client):
    recorded: dict[str, list[dict]] = {"audit": [], "research": [], "grandchild": [], "noir": []}

    def respond(body):
        text = _last_user_text(body)
        outputs = _tool_outputs(body)
        if "GRANDCHILD_LIT" in text:
            recorded["grandchild"].append(body)
            return [say("Grandchild synthesized primary sources.")]
        if "AUDIT_TASK" in text:
            recorded["audit"].append(body)
            if not outputs:
                return [call(
                    "set_system_prompt", 1,
                    system_prompt="You are a meticulous security auditor specializing in timing side-channels.",
                    reason="Task requires timing side-channel analysis",
                )]
            return [say("Completed timing audit under specialized prompt.")]
        if "RESEARCH_TASK" in text:
            recorded["research"].append(body)
            if not outputs:
                return [call("set_system_prompt", 1, preset="research", reason="Literature review task")]
            if len(outputs) == 1:
                return [call("spawn_subagent", 2, task="GRANDCHILD_LIT", title="Source check", wait=True)]
            return [say("Research subagent finished with grandchild.")]
        if "NOIR_TASK" in text:
            recorded["noir"].append(body)
            return [say("Rain hit the neon glass.")]
        if "ROOT_ORCHESTRATE" in text:
            if not outputs:
                return [call("spawn_subagent", 1, task="AUDIT_TASK", title="Security audit", wait=True)]
            if len(outputs) == 1:
                return [call("spawn_subagent", 2, task="RESEARCH_TASK", title="Literature review", wait=True)]
            if len(outputs) == 2:
                return [call(
                    "spawn_subagent", 3,
                    task="NOIR_TASK",
                    title="Noir scene",
                    prompt_preset="creative",
                    system_prompt="Write in terse, atmospheric noir prose.",
                    wait=True,
                )]
            return [say("All specialized subagents completed.")]
        return [say("Fallback")]

    srv = FakeResponses([respond] * 16)
    try:
        _configure_fake(client.hub.cwd, srv.url)
        root_id = _create_root(client, "Orchestrator")
        root_ctl = client.hub.controller(root_id)

        status, _ = client.request(f"/api/sessions/{root_id}/message", {"text": "ROOT_ORCHESTRATE"})
        assert status == 200
        wait_until(lambda: not root_ctl.busy and root_ctl.agent.meta.get("turn", 0) >= 4, timeout=15)

        # 1. Audit subagent: turn 1 inherited coding + self-prompt note; turn 2 ran under custom auditor prompt.
        assert len(recorded["audit"]) == 2
        audit_t1, audit_t2 = recorded["audit"]
        assert "set_system_prompt" in [t["name"] for t in audit_t1.get("tools") or []]
        assert "subagent system prompt" in (audit_t1.get("instructions") or "").lower()
        assert "security auditor specializing in timing side-channels" in (audit_t2.get("instructions") or "").lower()
        assert "coding agent" not in (audit_t2.get("instructions") or "").lower()
        assert "subagent system prompt" not in (audit_t2.get("instructions") or "").lower()

        # 2. Research subagent switched to built-in research preset; grandchild inherited research cleanly once.
        assert len(recorded["research"]) == 3
        for req in recorded["research"][1:]:
            assert "general research collaborator" in (req.get("instructions") or "").lower()
        assert len(recorded["grandchild"]) == 1
        gc_instr = recorded["grandchild"][0].get("instructions") or ""
        assert "general research collaborator" in gc_instr.lower()
        assert gc_instr.count("## Subagent system prompt") == 1

        # 3. Parent-overridden noir subagent started directly with creative + noir instructions and no self-nudge.
        assert len(recorded["noir"]) == 1
        noir_instr = recorded["noir"][0].get("instructions") or ""
        assert "creative writing collaborator" in noir_instr.lower()
        assert "terse, atmospheric noir prose" in noir_instr.lower()
        assert "## Subagent system prompt" not in noir_instr

        # 4. Tree API, Context API, and journal replay expose the updated prompt metadata cleanly.
        st_tree, tree = client.request(f"/api/sessions/{root_id}/subagents")
        assert st_tree == 200
        by_title = {c["title"]: c for c in tree["tree"]["children"]}
        audit_node = by_title["Security audit"]
        assert audit_node["prompt_preset"] == "custom"
        assert audit_node["prompt_label"] == "Custom"
        assert audit_node["prompt_source"] == "self"
        assert audit_node["prompt_reason"] == "Task requires timing side-channel analysis"

        research_node = by_title["Literature review"]
        assert research_node["prompt_preset"] == "research"
        assert research_node["prompt_label"] == "General research"
        assert research_node["prompt_source"] == "self"

        noir_node = by_title["Noir scene"]
        assert noir_node["prompt_preset"] == "custom"
        assert noir_node["prompt_source"] == "parent"

        st_ctx, ctx = client.request(f"/api/sessions/{audit_node['id']}/context")
        assert st_ctx == 200
        assert ctx["prompt_preset"] == "custom"
        assert ctx["prompt_label"] == "Custom"
        assert ctx["prompt_source"] == "self"
        assert ctx["prompt_reason"] == "Task requires timing side-channel analysis"
        assert "security auditor specializing in timing side-channels" in ctx["prompt"].lower()
        assert "## Subagent system prompt" not in ctx["prompt"]

        audit_dir = session.sessions_dir() / audit_node["id"]
        hist = control.history(audit_dir)
        set_calls = [ev for ev in hist if ev.get("type") == "tool" and ev.get("name") == "set_system_prompt"]
        assert len(set_calls) == 1
        assert set_calls[0]["ok"] is True
        assert set_calls[0]["status"] == "Custom"
    finally:
        srv.close()


def test_subagent_self_prompt_setting_can_be_disabled_via_settings(client):
    seen_child_req = []

    def respond(body):
        text = _last_user_text(body)
        outputs = _tool_outputs(body)
        if "LOCKED_CHILD" in text:
            seen_child_req.append(body)
            return [say("Child ran with inherited prompt only.")]
        if "LOCKED_ROOT" in text:
            if not outputs:
                return [call("spawn_subagent", 1, task="LOCKED_CHILD", title="Locked worker", wait=True)]
            return [say("Done.")]
        return [say("Fallback")]

    srv = FakeResponses([respond] * 6)
    try:
        _configure_fake(client.hub.cwd, srv.url)
        session.save_setting("subagent_self_prompt", False)
        root_id = _create_root(client, "Locked root")
        root_ctl = client.hub.controller(root_id)

        status, _ = client.request(f"/api/sessions/{root_id}/message", {"text": "LOCKED_ROOT"})
        assert status == 200
        wait_until(lambda: not root_ctl.busy and root_ctl.agent.meta.get("turn", 0) >= 2, timeout=15)

        assert len(seen_child_req) == 1
        req = seen_child_req[0]
        assert "set_system_prompt" not in [t["name"] for t in req.get("tools") or []]
        assert "## Subagent system prompt" not in (req.get("instructions") or "")
    finally:
        srv.close()


def test_child_config_model_override_resets_pricing_window_persistent_and_isolates_globals(tmp_path, monkeypatch):
    monkeypatch.setenv("FREEHAND_HOME", str(tmp_path / "home"))
    parent_cfg = {
        "provider": "openai-responses",
        "model": "gpt-6.3-astra",
        "api_base": "https://api.openai.com/v1",
        "auth": "api_key",
        "api_key_env": "OPENAI_API_KEY",
        "reasoning_effort": "persistent",
        "context_window": 1_050_000,
        "pricing_per_token": {"input": 0.00009, "cached_input": 0.00001, "output": 0.00018},
        "model_defaults": {
            "reasoning_effort": "high",
            "context_window": None,
            "max_output_tokens": None,
            "image_max_bytes": None,
            "request_extra": None,
            "service_tier": None,
        },
        "connection_id": "openai-main",
    }

    # Global settings changed to a different connection after parent started; none of it may leak into children.
    session.save_setting("provider", "openai-chat")
    session.save_setting("api_base", "https://other.example/v1")
    session.save_setting("model", "other-model")
    session.save_setting("max_output_tokens", 1234)
    session.save_setting("service_tier", "priority")

    same = subagents._child_config(parent_cfg, tmp_path)
    assert same["provider"] == "openai-responses"
    assert same["api_base"] == "https://api.openai.com/v1"
    assert same["model"] == "gpt-6.3-astra"
    assert same["reasoning_effort"] == "persistent"
    assert same["pricing_per_token"] == parent_cfg["pricing_per_token"]
    assert same["context_window"] == 1_050_000
    assert same["model_defaults"]["context_window"] is None
    assert same.get("max_output_tokens") is None
    assert same.get("service_tier") is None

    switched = subagents._child_config(parent_cfg, tmp_path, model="gpt-6.1-sol")
    assert switched["model"] == "gpt-6.1-sol"
    assert "pricing_per_token" not in switched
    assert switched["context_window"] == 500_000
    assert switched["reasoning_effort"] != "persistent"
    assert switched["reasoning_effort"] in session.model_efforts(switched, "gpt-6.1-sol")
    assert switched["model_defaults"]["context_window"] is None

    # Grandchild switching again gets its own window instead of being pinned to the child's.
    grandchild = subagents._child_config(switched, tmp_path, model="gpt-6.2-sol", reasoning_effort="low")
    assert grandchild["model"] == "gpt-6.2-sol"
    assert grandchild["context_window"] == 1_050_000
    assert grandchild["reasoning_effort"] == "low"

    with pytest.raises(ValueError, match="not supported"):
        subagents._child_config(parent_cfg, tmp_path, model="gpt-6.1-sol", reasoning_effort="persistent")
    with pytest.raises(ValueError, match="not supported"):
        subagents._child_config(parent_cfg, tmp_path, model="gpt-6.1-sol", reasoning_effort="ultra")


def test_child_config_gateway_routing_preserves_accounts_and_switches_protocol(tmp_path, monkeypatch):
    monkeypatch.setenv("FREEHAND_HOME", str(tmp_path / "home"))
    parent_cfg = {
        "provider": "openai-responses",
        "model": "gpt-6.1-sol",
        "api_base": "https://gw.example/v1",
        "auth": "api_key",
        "api_key_env": "GW_KEY",
        "reasoning_effort": "medium",
        "service_tier": "priority",
        "gateway": {
            "api_base": "https://gw.example/v1",
            "api_key_env": "GW_KEY",
            "accounts": {"claude-": "acct-claude"},
        },
        "accounts": {"claude-": "acct-claude"},
        "model_options": {"claude-haiku-4-5": {"max_output_tokens": 2048}},
        "model_defaults": {
            "reasoning_effort": "medium",
            "context_window": None,
            "max_output_tokens": None,
            "image_max_bytes": None,
            "request_extra": None,
            "service_tier": None,
        },
    }

    inherited = subagents._child_config(parent_cfg, tmp_path)
    assert inherited["provider"] == "openai-responses"
    assert inherited["accounts"] == {"claude-": "acct-claude"}
    assert inherited["api_key_env"] == "GW_KEY"
    assert inherited["service_tier"] == "priority"

    routed = subagents._child_config(parent_cfg, tmp_path, model="claude-haiku-4-5")
    assert routed["provider"] == "anthropic"
    assert routed["api_base"] == "https://gw.example"
    assert routed["api_key_env"] == "GW_KEY"
    assert routed["accounts"] == {"claude-": "acct-claude"}
    assert routed["context_window"] == 200_000
    assert routed["max_output_tokens"] == 2048
    assert "service_tier" not in routed


def test_spawn_subagent_validates_inputs_overrides_model_and_surfaces_child_errors(client):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from fakes import SERVER_POLL_INTERVAL, send_json, send_sse, stream_events

    seen_reqs: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n))
            seen_reqs.append(body)
            model = body.get("model")
            if model == "no-such-model":
                send_json(self, 404, {"error": {"message": "The model `no-such-model` does not exist"}})
                return
            text = _last_user_text(body)
            outputs = _tool_outputs(body)
            if "GOOD_MODEL_CHILD" in text:
                output = [say(f"Child ran on {model}.")]
            elif "PARENT_MODEL_FLOW" in text:
                if not outputs:
                    output = [
                        call("spawn_subagent", 1, task="GOOD_MODEL_CHILD", title="Fast worker",
                             model="gpt-6.1-sol", reasoning_effort="low", wait=True),
                        call("spawn_subagent", 2, task="BAD_MODEL_CHILD", title="Broken worker",
                             model="no-such-model", wait=True),
                    ]
                else:
                    output = [say("Parent finished inspecting both subagents.")]
            else:
                output = [say("Fallback")]
            k = len(seen_reqs)
            full = [{"type": "reasoning", "id": f"rs{k}", "summary": [], "encrypted_content": f"enc{k}"}] + output
            resp = {"id": f"resp{k}", "status": "completed", "model": model, "output": full,
                    "usage": {"input_tokens": 500, "input_tokens_details": {"cached_tokens": 100},
                              "output_tokens": 40, "output_tokens_details": {"reasoning_tokens": 10}}}
            if body.get("stream"):
                send_sse(self, stream_events(resp))
            else:
                send_json(self, 200, resp)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    url = f"http://127.0.0.1:{httpd.server_address[1]}"
    threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": SERVER_POLL_INTERVAL}, daemon=True).start()
    try:
        _configure_fake(client.hub.cwd, url)
        root_id = _create_root(client, "Model override root")
        root_dir = session.sessions_dir() / root_id
        tool = subagents.SubagentTool(root_dir, client.hub.cwd, client.hub.subagents)

        # Validation failures reject cleanly before creating any child session.
        bad_ctrl = json.loads(tool("spawn_subagent", {"task": "X", "model": "gpt-5\nmalicious"}))
        assert bad_ctrl["ok"] is False
        assert "control characters" in bad_ctrl["error"]

        bad_len = json.loads(tool("spawn_subagent", {"task": "X", "model": "m" * 1001}))
        assert bad_len["ok"] is False

        bad_effort = json.loads(tool("spawn_subagent", {"task": "X", "model": "gpt-6.1-sol",
                                                        "reasoning_effort": "bogus"}))
        assert bad_effort["ok"] is False
        assert "not supported" in bad_effort["error"]
        assert session.subagent_ids(root_dir) == []

        root_ctl = client.hub.controller(root_id)
        status, _ = client.request(f"/api/sessions/{root_id}/message", {"text": "PARENT_MODEL_FLOW"})
        assert status == 200
        wait_until(lambda: not root_ctl.busy and root_ctl.agent.meta.get("turn", 0) >= 2, timeout=15)

        good_reqs = [r for r in seen_reqs if r.get("model") == "gpt-6.1-sol"]
        assert len(good_reqs) == 1
        assert (good_reqs[0].get("reasoning") or {}).get("effort") == "low"

        st_tree, tree = client.request(f"/api/sessions/{root_id}/subagents")
        assert st_tree == 200
        by_title = {n["title"]: n for n in tree["children"]}

        good_node = by_title["Fast worker"]
        assert good_node["model"] == "gpt-6.1-sol"
        assert good_node["reasoning_effort"] == "low"
        assert good_node["error"] == ""

        bad_node = by_title["Broken worker"]
        assert bad_node["model"] == "no-such-model"
        assert bad_node["status"] == "error"
        assert "no-such-model" in bad_node["error"]

        # Parent tool outputs received the structured error on the failed child.
        parent_final = seen_reqs[-1]
        outputs = _tool_outputs(parent_final)
        by_id = {o["id"]: o for o in outputs if o.get("ok") and o.get("id")}
        assert by_id[good_node["id"]]["reply"] == "Child ran on gpt-6.1-sol."
        assert by_id[good_node["id"]]["error"] == ""
        assert by_id[bad_node["id"]]["status"] == "error"
        assert by_id[bad_node["id"]]["reply"] == ""
        assert "no-such-model" in by_id[bad_node["id"]]["error"]

        # Newer un-journaled workbench.json error still surfaces via _last_error_summary.
        bad_dir = session.sessions_dir() / bad_node["id"]
        (bad_dir / ".state" / "workbench.json").write_text(
            json.dumps({"outcome": "error", "time": time.time() + 10, "summary": "RuntimeError('boom')"}),
            encoding="utf-8",
        )
        assert "boom" in subagents._last_error_summary(bad_dir, {}, "error")
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_pinned_and_project_sidebar_subagent_toggles_stay_independent():
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    web_dir = Path(server.__file__).parent / "web"
    result = subprocess.run(
        [node, str(Path(__file__).with_name("web_subagents_sidebar.js")), str(web_dir / "subagents.js")],
        capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout == "ok\n"
    # Verify app.js passes distinct sidebar scopes for pinned and project/conversation rows.
    app_js = (web_dir / "app.js").read_text(encoding="utf-8")
    assert 'decorateSidebarRow(row, s, scope)' in app_js
    assert 'sessionRow(s, s.project, true, "pinned")' in app_js
    assert 'sessionRow(s, undefined, false, scope)' in app_js
