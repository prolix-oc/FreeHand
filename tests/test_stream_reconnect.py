"""Tests for preserving in-flight streamed data across mid-stream connects and mobile SSE reconnects."""
from __future__ import annotations

import json
import shutil
import subprocess
import threading
import time
from pathlib import Path
from urllib.request import Request, urlopen

import pytest

from freehand import control, server, session


def _new_controller(tmp_path: Path) -> control.Controller:
    d = session.create(tmp_path, interactive=True)
    return control.Controller(d, tmp_path)


def test_opening_history_preserves_in_flight_reasoning_and_text_blocks(tmp_path):
    c = _new_controller(tmp_path)
    try:
        c.observe("model_call", {"turn": 1})
        c.observe("stream", {"event": "response.reasoning_summary_text.delta", "data": {"delta": "First "}})
        c.observe("stream", {"event": "response.reasoning_summary_text.delta", "data": {"delta": "thought"}})
        c.observe("stream", {"event": "response.reasoning_summary_part.done", "data": {}})
        c.observe("stream", {"event": "response.reasoning_summary_text.delta", "data": {"delta": "Second thought"}})
        c.observe("stream", {"event": "response.output_text.delta", "data": {"delta": "Partial "}})
        c.observe("stream", {"event": "response.output_text.delta", "data": {"delta": "reply"}})

        snap = c.opening_history(recent=True)
        assert snap is not None
        assert snap["said"] == "Partial reply"
        assert snap["said_turn"] == 1
        assert snap["live"] == {
            "turn": 1,
            "blocks": [
                {"type": "reasoning", "text": "First thought", "done": True},
                {"type": "reasoning", "text": "Second thought", "done": True},
                {"type": "text", "text": "Partial reply", "done": False},
            ],
            "tool_output": "",
            "user": None,
        }
    finally:
        c.closed = True


def test_opening_history_preserves_live_bash_tool_output_until_tool_finishes(tmp_path):
    c = _new_controller(tmp_path)
    try:
        c.agent.journal("tool_call", tool="bash", args=json.dumps({"command": "echo hi"}))
        c.emit({"type": "tool_start", "name": "bash", "args": {"command": "echo hi"}})
        c.emit({"type": "tool_output", "delta": "line 1\n"})
        c.emit({"type": "tool_output", "delta": "line 2\n"})

        snap = c.opening_history(recent=True)
        assert snap is not None
        assert snap["history"][-1]["type"] == "tool"
        assert snap["history"][-1]["done"] is False
        assert snap["live"]["tool_output"] == "line 1\nline 2\n"

        c.agent.journal("tool_result", tool="bash", output="line 1\nline 2\n[exit 0, 0.1s]")
        c.emit({"type": "tool_end", "name": "bash", "output": "line 1\nline 2\n", "ok": True, "status": "exit 0"})

        done_snap = c.opening_history(recent=True)
        assert done_snap is not None
        assert done_snap["live"] is None
    finally:
        c.closed = True


def test_opening_history_preserves_pending_user_message_before_journal(tmp_path):
    c = _new_controller(tmp_path)
    try:
        c.emit({"type": "user", "text": "Start streaming", "images": 0, "n": 0})
        snap = c.opening_history(recent=True)
        assert snap is not None
        assert snap["live"]["user"] == {"type": "user", "text": "Start streaming", "images": 0, "n": 0}

        c.agent.journal("user", text="Start streaming")
        after = c.opening_history(recent=True)
        assert after is not None
        assert after["live"] is None
    finally:
        c.closed = True


def test_opening_history_deduplicates_once_journal_writes_reasoning_and_assistant(tmp_path):
    c = _new_controller(tmp_path)
    try:
        c.observe("model_call", {"turn": 1})
        c.observe("stream", {"event": "response.reasoning_summary_text.delta", "data": {"delta": "Plan"}})
        c.observe("stream", {"event": "response.output_text.delta", "data": {"delta": "Answer"}})

        c.agent.journal("reasoning", text="Plan")
        mid = c.opening_history(recent=True)
        assert mid is not None
        assert mid["live"]["blocks"] == [{"type": "text", "text": "Answer", "done": False}]

        c.agent.journal("assistant", text="Answer")
        final = c.opening_history(recent=True)
        assert final is not None
        assert final["said"] == ""
        assert final["live"] is None
    finally:
        c.closed = True


def test_sse_buffer_replays_long_stream_without_overflow(tmp_path):
    c = _new_controller(tmp_path)
    try:
        assert c.buffer.maxlen >= 2000
        c.observe("model_call", {"turn": 1})
        start_seq = c.seq
        for i in range(1000):
            c.emit({"type": "text", "delta": f"{i} "})
        missed = c.replay_after(start_seq)
        assert missed is not None
        assert len(missed) == 1000
        assert missed[0]["delta"] == "0 "
        assert missed[-1]["delta"] == "999 "
    finally:
        c.closed = True


def test_sse_overflow_snapshot_includes_live_reasoning_and_text_and_ping_event(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "PING_S", 0.05)
    httpd, hub = server.make_server(tmp_path, 0, host="127.0.0.1")
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        d = session.create(tmp_path, interactive=True)
        c = hub.controller(d.name)
        c.observe("model_call", {"turn": 1})
        c.observe("stream", {"event": "response.reasoning_summary_text.delta", "data": {"delta": "Reasoning first"}})
        c.observe("stream", {"event": "response.reasoning_summary_part.done", "data": {}})
        for _ in range(c.buffer.maxlen + 5):
            c.emit({"type": "text", "delta": "x"})

        ticket = hub.issue_ticket(f"/api/sessions/{d.name}/")
        url = f"http://127.0.0.1:{port}/api/sessions/{d.name}/events?after=1&ticket={ticket}"
        req = Request(url, headers={"Accept": "text/event-stream"})
        with urlopen(req, timeout=5) as resp:
            hello = None
            saw_ping = False
            deadline = time.monotonic() + 3.0
            event_name = None
            while time.monotonic() < deadline and (hello is None or not saw_ping):
                line = resp.readline().decode("utf-8", errors="replace").strip()
                if line.startswith("event: "):
                    event_name = line[7:]
                elif line.startswith("data: "):
                    payload = json.loads(line[6:])
                    if event_name == "ping":
                        saw_ping = True
                    elif payload.get("type") == "hello":
                        hello = payload
                    event_name = None
            assert hello is not None
            assert hello["resumed"] is False
            snap = hello["snapshot"]
            assert snap["live"]["blocks"][0] == {"type": "reasoning", "text": "Reasoning first", "done": True}
            assert snap["live"]["blocks"][1] == {"type": "text", "text": "x" * (c.buffer.maxlen + 5), "done": False}
            assert saw_ping is True
    finally:
        httpd.shutdown()
        httpd.server_close()
        for ctrl in hub.controllers.values():
            ctrl.closed = True


@pytest.mark.parametrize("mode", [
    "mid_stream_connect",
    "closed_reconnect_preserves_dom",
    "overflow_snapshot_hydrates_live",
    "stale_zombie_socket_reconnects",
])
def test_web_stream_reconnect_js(mode):
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    result = subprocess.run(
        [node, str(Path(__file__).with_name("web_stream_reconnect.js")), mode,
         str(Path(server.__file__).parent / "web" / "app.js")],
        capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, result.stderr + result.stdout
