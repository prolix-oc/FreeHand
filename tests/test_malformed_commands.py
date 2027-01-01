"""Tests for malformed tool-call recovery, diagnostic retry, and inline failed-command editing."""
from __future__ import annotations

import json
import threading
from urllib.request import Request, urlopen

import pytest

from fakes import FakeResponses, call, say
from freehand import control, server, session
from freehand.runtime import agent as rt_agent
from freehand.runtime import providers as rt_providers


def test_wire_sanitization_prevents_poisoned_json_arguments_across_providers():
    bad = '{"command": "echo \'unclosed'
    safe = rt_providers._safe_arguments_json(bad)
    parsed = json.loads(safe)
    assert parsed == {"_malformed_arguments": bad}

    # Chat.body sanitizes without mutating agent.items
    chat = rt_providers.Chat()
    dummy_chat = type("A", (), {
        "cfg": {"model": "gpt-4o", "api_base": "https://api.openai.com/v1"},
        "prompt": "sys",
        "tools": [],
        "meta": {"session_id": "s1"},
        "items": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": bad}},
            ]},
            {"role": "tool", "tool_call_id": "c1", "content": "error"},
        ],
    })()
    body = chat.body(dummy_chat)
    sent_args = body["messages"][2]["tool_calls"][0]["function"]["arguments"]
    assert json.loads(sent_args) == {"_malformed_arguments": bad}
    assert dummy_chat.items[1]["tool_calls"][0]["function"]["arguments"] == bad

    # Responses.body sanitizes without mutating agent.items
    resp = rt_providers.Responses()
    dummy_resp = type("A", (), {
        "cfg": {"model": "gpt-5", "api_base": "https://api.openai.com/v1"},
        "prompt": "sys",
        "tools": [],
        "meta": {"session_id": "s1"},
        "items": [
            {"type": "function_call", "call_id": "c1", "name": "bash", "arguments": bad},
            {"type": "function_call_output", "call_id": "c1", "output": "error"},
        ],
    })()
    rbody = resp.body(dummy_resp, plan=False)
    assert json.loads(rbody["input"][0]["arguments"]) == {"_malformed_arguments": bad}
    assert dummy_resp.items[0]["arguments"] == bad

    # Cross-provider conversion sanitizes too
    converted_chat = rt_providers.responses_to_chat(dummy_resp.items)
    assert json.loads(converted_chat[0]["tool_calls"][0]["function"]["arguments"]) == {"_malformed_arguments": bad}
    converted_resp = rt_providers.chat_to_responses(dummy_chat.items)
    fc = next(it for it in converted_resp if it.get("type") == "function_call")
    assert json.loads(fc["arguments"]) == {"_malformed_arguments": bad}


def test_incomplete_response_marks_calls_invalid_for_chat_and_responses():
    chat = rt_providers.Chat()
    _, c_calls, _ = chat.digest({
        "status": "incomplete",
        "output": {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": '{"command": "ls"}'}},
        ]},
    })
    assert "cut off" in c_calls[0]["invalid"]

    resp = rt_providers.Responses()
    _, r_calls, _ = resp.digest({
        "status": "incomplete",
        "output": [{"type": "function_call", "call_id": "c1", "name": "bash", "arguments": '{"command": "ls"}'}],
    })
    assert "cut off" in r_calls[0]["invalid"]


def test_malformed_json_tool_call_diagnoses_flaw_and_preserves_journal_history(tmp_path):
    bad_raw = '{"command": "echo \'hello'
    srv = FakeResponses([
        [{"type": "function_call", "call_id": "c_bad", "name": "bash", "arguments": bad_raw}],
        [say("Fixed it after seeing the diagnosis.")],
    ])
    try:
        session.save_setting("api_base", srv.url)
        d = session.create(tmp_path, interactive=True)
        ag = rt_agent.Agent(d)
        ag.start()
        status, reply = ag.submit("run echo")
        assert status == "replied"
        assert reply == "Fixed it after seeing the diagnosis."

        # Second request received valid JSON on the wire AND a diagnostic tool result
        second_input = srv.requests[1]["input"]
        fc = next(it for it in second_input if it.get("type") == "function_call")
        assert json.loads(fc["arguments"]) == {"_malformed_arguments": bad_raw}
        out = next(it for it in second_input if it.get("type") == "function_call_output")
        assert "missing closing quote" in out["output"]
        assert "echo 'hello" in out["output"]

        # Journal & control.history preserve the extracted command and real error instead of blank/no result
        hist = control.history(d)
        tool_entry = next(e for e in hist if e["type"] == "tool")
        assert tool_entry["call_id"] == "c_bad"
        assert tool_entry["ok"] is False
        assert tool_entry["status"] == "not run"
        assert tool_entry["args"]["command"] == "echo 'hello"
        assert "missing closing quote" in tool_entry["output"]
    finally:
        srv.close()


def test_repeated_unclosed_quote_bash_command_stops_loop_and_resumes_with_diagnosis(tmp_path):
    bad_cmd = "echo 'hello"
    srv = FakeResponses([
        [call("bash", 1, command=bad_cmd)],
        [call("bash", 2, command=bad_cmd)],
        [call("bash", 3, command="echo 'hello'")],
        [say("All good now.")],
    ])
    try:
        session.save_setting("api_base", srv.url)
        d = session.create(tmp_path, interactive=True)
        ag = rt_agent.Agent(d)
        ag.start()
        status, summary = ag.submit("say hello")
        assert status == "error"
        assert "missing closing quote" in summary
        failed = ag.meta["last_failed_command"]
        assert failed["kind"] == "bash_syntax"
        assert failed["command"] == bad_cmd

        # Resuming attaches the explicit syntax diagnosis so the model knows why the command failed
        status2, reply2 = ag.submit(rt_agent.Resume(ag.meta["turn"]))
        assert status2 == "replied"
        assert reply2 == "All good now."
        resumed_input = srv.requests[2]["input"]
        outputs = [it["output"] for it in resumed_input if it.get("type") == "function_call_output"]
        assert any("[diagnosis: missing closing quote" in o for o in outputs)
    finally:
        srv.close()


def test_edit_failed_command_in_place_and_continue_via_http_api(tmp_path):
    bad_cmd = "echo 'hello"
    srv = FakeResponses([
        [call("bash", 1, command="echo step1")],
        [call("bash", 2, command=bad_cmd)],
        [call("bash", 3, command=bad_cmd)],
        [say("Continued seamlessly after your edited command.")],
    ])
    httpd, hub = server.make_server(tmp_path, 0, host="127.0.0.1")
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        session.save_setting("api_base", srv.url)
        d = session.create(tmp_path, interactive=True)
        c = hub.controller(d.name)
        c.send("do work")
        c.worker.join(10)
        assert not c.busy
        st = c.state()
        assert st["failed_command"] is not None
        assert st["failed_command"]["command"] == bad_cmd
        cid = st["failed_command"]["call_id"]

        # Edit the failed command via POST /api/sessions/<id>/edit-command
        body = json.dumps({"command": "echo 'hello'", "call_id": cid, "resume": True}).encode("utf-8")
        req = Request(
            f"http://127.0.0.1:{port}/api/sessions/{d.name}/edit-command",
            data=body,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {hub.token}"},
            method="POST",
        )
        with urlopen(req, timeout=5) as resp:
            assert resp.status == 200
            assert json.loads(resp.read()) == {"result": "started"}

        c.worker.join(10)
        assert not c.busy
        assert c.state()["failed_command"] is None
        # Earlier step1 is still intact in transcript (no rewind!), and the edited command succeeded
        assert len(srv.requests) == 4
        final_input = srv.requests[3]["input"]
        outputs = [it["output"] for it in final_input if it.get("type") == "function_call_output"]
        assert any("step1" in o for o in outputs)
        assert any("hello\n[exit 0," in o for o in outputs)
    finally:
        for ctrl in hub.controllers.values():
            ctrl.closed = True
        httpd.shutdown()
        httpd.server_close()
        srv.close()


@pytest.mark.parametrize("provider_name,items", [
    (
        "openai-responses",
        [
            {"type": "function_call", "call_id": "c1", "name": "bash", "arguments": '{"command": "echo \'bad'},
            {"type": "function_call_output", "call_id": "c1", "output": "invalid JSON"},
        ],
    ),
    (
        "openai-chat",
        [
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": '{"command": "echo \'bad'}},
            ]},
            {"role": "tool", "tool_call_id": "c1", "content": "invalid JSON"},
        ],
    ),
    (
        "anthropic",
        [
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "c1", "name": "bash", "input": {"command": "echo 'bad"}},
            ]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "exit 2"}]},
        ],
    ),
    (
        "gemini",
        [
            {"role": "model", "parts": [{"functionCall": {"name": "bash", "args": {"command": "echo 'bad"}}}]},
            {"role": "user", "parts": [{"functionResponse": {"name": "bash", "response": {"output": "exit 2"}}}]},
        ],
    ),
])
def test_run_edited_command_updates_all_provider_formats(tmp_path, provider_name, items):
    d = session.create(tmp_path, interactive=True)
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    cfg["provider"] = provider_name
    (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    ag = rt_agent.Agent(d)
    ag.start()
    ag.items = items
    ag.save_transcript()

    cid = None if provider_name == "gemini" else "c1"
    status, _ = ag.run_edited_command("echo fixed_ok", call_id=cid, resume=False)
    assert status == "replied"
    out = ag._get_tool_result_text("c1" if cid else "bash", 0)
    assert "fixed_ok" in out
    assert "[exit 0," in out


def test_tool_use_failed_can_be_recovered_by_editing_command(tmp_path):
    d = session.create(tmp_path, interactive=True)
    ag = rt_agent.Agent(d)
    ag.start()
    ag.items = [ag.provider.user([{"type": "text", "text": "run echo"}])]
    ag.meta["status"] = "error"
    ag.meta["last_failed_command"] = {
        "call_id": None, "tool": "bash", "command": "echo 'broken",
        "diagnosis": "API rejected malformed tool call", "kind": "tool_use_failed",
    }
    ag.save_transcript()
    ag.save_meta()

    status, _ = ag.run_edited_command("echo 'fixed'", call_id=None, resume=False)
    assert status == "replied"
    assert any(it.get("type") == "function_call" for it in ag.items)
    assert any(it.get("type") == "function_call_output" and "fixed" in str(it.get("output")) for it in ag.items)


def test_non_bash_tool_error_in_journal_does_not_crash_history(tmp_path):
    d = session.create(tmp_path, interactive=True)
    c = control.Controller(d, tmp_path)
    try:
        c.agent.journal("tool_call", tool="request_user_input", call_id="q1", args='{"_raw": "bad"}')
        c.agent.journal("tool_error", tool="request_user_input", call_id="q1", error="invalid JSON")
        hist = control.history(d)
        tool = next(e for e in hist if e["type"] == "tool")
        assert tool["name"] == "request_user_input"
        assert tool["ok"] is False
        assert tool["status"] == "not run"
        assert "invalid JSON" in tool["output"]
    finally:
        c.closed = True


def test_live_turn_end_event_includes_failed_command_for_inline_editor(tmp_path):
    bad_cmd = "echo 'unclosed"
    srv = FakeResponses([
        [call("bash", 1, command=bad_cmd)],
        [call("bash", 2, command=bad_cmd)],
    ])
    try:
        session.save_setting("api_base", srv.url)
        d = session.create(tmp_path, interactive=True)
        c = control.Controller(d, tmp_path)
        events = []
        c.listeners.append(events.append)
        try:
            c.send("run broken")
            c.worker.join(10)
            te = next(e for e in events if e["type"] == "turn_end")
            assert te["status"] == "error"
            assert te["failed_command"]["command"] == bad_cmd
            assert "missing closing quote" in te["failed_command"]["diagnosis"]
        finally:
            c.closed = True
    finally:
        srv.close()
