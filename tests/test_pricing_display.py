"""Per-model prices with cache writes and the long-context tier; how reasoning summaries and costs are shown."""
from __future__ import annotations

import io

import pytest
from rich.console import Console

from fakes import load_runtime
from freehand import ui
from freehand.runtime import providers


def charge(tmp_path, model, usage, pricing=None):
    mod = load_runtime(tmp_path / "s")
    agent = mod.Agent(tmp_path / "s")
    agent.cfg.update(model=model, pricing_per_token=pricing)
    agent.account({"usage": usage})
    return agent.meta


def usage(inp, cached=0, written=0, out=0):
    return {"input_tokens": inp, "output_tokens": out,
            "input_tokens_details": {"cached_tokens": cached, "cache_write_tokens": written}}


def test_gpt_6_1_sol_bills_reads_writes_and_plain_input_separately(tmp_path):
    m = charge(tmp_path, "gpt-6.1-sol", usage(100_000, cached=80_000, written=15_000, out=2_000))
    expected = 5_000 * 2e-6 + 80_000 * 0.1e-6 + 15_000 * 2.5e-6 + 2_000 * 10e-6
    assert m["cost_usd"] == pytest.approx(expected) and m["cost_known"] is True
    assert m["cache_write_tokens"] == 15_000


def test_requests_above_272k_input_use_the_long_context_rates(tmp_path):
    m = charge(tmp_path, "gpt-6-astra", usage(300_000, cached=200_000, out=1_000))
    assert m["cost_usd"] == pytest.approx(100_000 * 20e-6 + 200_000 * 2e-6 + 1_000 * 75e-6)


def test_a_flat_price_without_cache_write_bills_writes_as_plain_input(tmp_path):
    """An explicit flat rate without a cache write price bills writes as ordinary input."""
    flat = {"input": 1e-5, "cached_input": 1e-6, "output": 5e-5}
    m = charge(tmp_path, "gpt-6-astra", usage(10_000, cached=6_000, written=3_000, out=100), pricing=flat)
    assert m["cost_usd"] == pytest.approx(4_000 * 1e-5 + 6_000 * 1e-6 + 100 * 5e-5)


@pytest.mark.parametrize("cost_details", [None, {"upstream_inference_cost": "unavailable"}])
def test_dotted_claude_slug_uses_list_price_without_reported_upstream_cost(tmp_path, cost_details):
    u = providers.Chat.usage({"prompt_tokens": 10, "completion_tokens": 2, "cost": 0, "is_byok": True,
                              "cost_details": cost_details})
    m = charge(tmp_path, "anthropic/claude-sonnet-5.5", u)
    assert m["cost_usd"] == pytest.approx(10 * 2e-6 + 2 * 10e-6)


def test_byok_router_fee_alone_is_not_a_known_total(tmp_path):
    u = providers.Chat.usage({"cost": 0.00001, "is_byok": True})
    assert charge(tmp_path, "unpriced-model", u)["cost_known"] is False


def test_byok_reported_zero_is_not_an_estimate(tmp_path):
    u = providers.Chat.usage({"prompt_tokens": 10, "cost": 0, "is_byok": True,
                              "cost_details": {"upstream_inference_cost": 0}})
    m = charge(tmp_path, "anthropic/claude-sonnet-5.5", u)
    assert m["cost_known"] is True and m["cost_usd"] == 0


@pytest.mark.parametrize("cost", [0, 0.00005])
def test_non_byok_dotted_claude_keeps_reported_cost(tmp_path, cost):
    u = providers.Chat.usage({"prompt_tokens": 10, "completion_tokens": 2, "cost": cost, "is_byok": False,
                              "cost_details": {"upstream_inference_cost": 0.00007}})
    m = charge(tmp_path, "anthropic/claude-sonnet-5.5", u)
    assert m["cost_usd"] == cost


def test_explicit_prices_override_openrouter_byok_cost(tmp_path):
    u = providers.Chat.usage({"prompt_tokens": 10, "completion_tokens": 2, "cost": 0, "is_byok": True,
                              "cost_details": {"upstream_inference_cost": 0.00007}})
    m = charge(tmp_path, "anthropic/claude-sonnet-5.5", u, pricing={"output": 0.0001})
    assert m["cost_usd"] == pytest.approx(0.0002)


def summary_events(text):
    yield "response.reasoning_summary_part.added", {}
    for i in range(0, len(text), 7):
        yield "response.reasoning_summary_text.delta", {"delta": text[i:i + 7]}
    yield "response.reasoning_summary_part.done", {}
    yield "response.output_item.done", {"item": {"type": "reasoning"}}


@pytest.mark.parametrize("mode, title, body", [("titles", True, False), ("full", True, True), ("off", False, False)])
def test_reasoning_summaries_by_mode(mode, title, body):
    buf = io.StringIO()
    r = ui.Renderer(Console(file=buf, force_terminal=False, width=120), thinking=mode)
    for event, data in summary_events("**Exploring project requirements**\n\nI need to check Python 3.9 support."):
        r("stream", {"event": event, "data": data})
        if event.endswith("part.done"):
            assert buf.getvalue() == "" and r.title == "Exploring project requirements"   # in the activity line
    out = buf.getvalue()
    assert ("◇ Explored project requirements" in out) == title
    assert ("I need to check Python 3.9 support." in out) == body
    assert "**" not in out


def test_a_summary_without_a_title_shows_its_first_line():
    buf = io.StringIO()
    r = ui.Renderer(Console(file=buf, force_terminal=False, width=120), thinking="titles")
    for event, data in summary_events("Checking the tests first.\nThen the server."):
        r("stream", {"event": event, "data": data})
    assert "◇ Checked the tests first." in buf.getvalue() and "Then the server" not in buf.getvalue()


@pytest.mark.parametrize("title, done", [
    ("Clarifying terminal-bench4", "Clarified terminal-bench4"), ("Planning the fix", "Planned the fix"),
    ("Exploring caching options", "Explored caching options"), ("Reading and writing files", "Read and wrote files"),
    ("Rethinking the approach", "Rethought the approach"), ("Playing it safe", "Played it safe"),
    ("Agreeing on names", "Agreed on names"), ("Pricing details", "Pricing details"), ("Next steps", "Next steps"),
])
def test_finished_reasoning_titles_are_put_in_the_past_tense(title, done):
    assert ui.past_tense(title) == done


def test_an_interrupted_reasoning_step_keeps_its_title():
    buf = io.StringIO()
    r = ui.Renderer(Console(file=buf, force_terminal=False, width=120))
    r("stream", {"event": "response.reasoning_summary_text.delta", "data": {"delta": "**Checking the server**"}})
    r.interrupted()
    assert "◇ Checking the server" in buf.getvalue()


def test_context_edit_notice_reports_the_size_change():
    buf = io.StringIO()
    r = ui.Renderer(Console(file=buf, force_terminal=False, width=120))
    r("transcript_edit", {"when": "mid-turn", "before": 61, "after": 61, "bytes_before": 186_000, "bytes_after": 42_000,
                          "tokens_before": 48_200, "tokens_after_est": 10_884})
    assert " ◆ The model edited its own context · 48.2K → ≈10.9K tokens (-77%)" in buf.getvalue()


def test_plan_sign_in_cost_is_labelled_as_api_equivalent(tmp_path):
    mod = load_runtime(tmp_path / "s")
    agent = mod.Agent(tmp_path / "s")
    agent.meta.update(input_tokens=1000, cost_usd=0.42, auth="chatgpt")
    assert "≈$0.42 at API prices" in ui.status_text(agent)
    agent.meta["auth"] = "api_key"
    assert "· $0.42" in ui.status_text(agent) and "API prices" not in ui.status_text(agent)

def test_usage_state_tracks_caching_and_total_cost_across_calls_and_model_switches(tmp_path):
    mod = load_runtime(tmp_path / "s")
    agent = mod.Agent(tmp_path / "s")
    agent.cfg.update(model="claude-sonnet-4-6", context_window=200_000)
    # Call 1: 2k plain ($3/M), 0 read, 18k write ($3.75/M), 500 out ($15/M)
    agent.account({"usage": usage(20_000, cached=0, written=18_000, out=500)})
    # Call 2: switch to claude-haiku-4-5 ($1/M in, $0.10/M read, $1.25/M write, $5/M out)
    agent.cfg["model"] = "claude-haiku-4-5"
    agent.account({"usage": usage(25_000, cached=18_000, written=5_000, out=1_000)})

    u = ui.usage_state(agent)
    expected_in = 2_000 * 3e-6 + 2_000 * 1e-6
    expected_read = 18_000 * 0.10e-6
    expected_write = 18_000 * 3.75e-6 + 5_000 * 1.25e-6
    expected_out = 500 * 15e-6 + 1_000 * 5e-6
    assert u["cost_known"] is True
    assert u["input_cost_usd"] == pytest.approx(expected_in)
    assert u["cache_read_cost_usd"] == pytest.approx(expected_read)
    assert u["cache_write_cost_usd"] == pytest.approx(expected_write)
    assert u["cache_cost_usd"] == pytest.approx(expected_read + expected_write)
    assert u["output_cost_usd"] == pytest.approx(expected_out)
    assert u["cost_usd"] == pytest.approx(expected_in + expected_read + expected_write + expected_out)


def test_usage_state_handles_keepalive_legacy_sessions_and_unknown_pricing(tmp_path):
    mod = load_runtime(tmp_path / "s")
    agent = mod.Agent(tmp_path / "s")
    events = []
    agent.observer = lambda kind, data: events.append(kind)
    agent.cfg.update(model="gpt-6.1-sol", context_window=400_000)
    agent.account({"usage": usage(100_000, cached=80_000, written=15_000, out=2_000)})
    agent._last_cache_tokens = 80_000
    agent.account({"usage": usage(80_000, cached=80_000, written=0, out=0)}, keepalive=True)
    assert events == ["usage", "usage"]
    u = ui.usage_state(agent)
    assert u["cache_keepalives"] == 1
    assert u["cache_keepalive_cost_usd"] == pytest.approx(80_000 * 0.1e-6)
    assert u["cache_read_cost_usd"] == pytest.approx(160_000 * 0.1e-6)
    assert u["cache_write_cost_usd"] == pytest.approx(15_000 * 2.5e-6)
    assert u["cache_cost_usd"] == pytest.approx(160_000 * 0.1e-6 + 15_000 * 2.5e-6)

    # Legacy session saved before per-bucket costs were recorded: falls back to estimating from model rates.
    legacy = mod.Agent(tmp_path / "legacy")
    legacy.cfg.update(model="gpt-6.1-sol", context_window=400_000)
    legacy.meta.update(input_tokens=100_000, cached_tokens=80_000, cache_write_tokens=15_000, output_tokens=2_000,
                       last_context_tokens=100_000, cost_usd=0.0755, cost_known=True)
    lu = ui.usage_state(legacy)
    assert lu["cache_read_cost_usd"] == pytest.approx(80_000 * 0.1e-6)
    assert lu["cache_write_cost_usd"] == pytest.approx(15_000 * 2.5e-6)
    assert lu["cache_cost_usd"] == pytest.approx(80_000 * 0.1e-6 + 15_000 * 2.5e-6)

    # Opaque provider-reported cost without per-token rates: total is known, breakdown is omitted.
    opaque = mod.Agent(tmp_path / "opaque")
    opaque.cfg.update(model="unknown-gateway-model")
    opaque.account({"usage": {**usage(10_000, cached=5_000, out=200), "cost_usd": 0.12}})
    ou = ui.usage_state(opaque)
    assert ou["cost_known"] is True and ou["cost_usd"] == pytest.approx(0.12)
    assert ou["cache_cost_usd"] is None

    # Completely unpriced model: cost_known is False and all cost fields are None.
    unpriced = mod.Agent(tmp_path / "unpriced")
    unpriced.cfg.update(model="unknown-gateway-model")
    unpriced.account({"usage": usage(10_000, cached=6_000, out=200)})
    uu = ui.usage_state(unpriced)
    assert uu["cost_known"] is False and uu["cost_usd"] is None and uu["cache_cost_usd"] is None
    assert uu["cached_tokens"] == 6_000

    # Gemini /v1beta model caching cost breakdown (e.g. gemini-4-neon: $3/M in, $0.15/M cached, $15/M out).
    gem = mod.Agent(tmp_path / "gemini")
    gem.cfg.update(provider="gemini", model="gemini-4-neon", context_window=1_048_576)
    gem.account({"usage": usage(100_000, cached=80_000, written=0, out=2_000)})
    gu = ui.usage_state(gem)
    assert gu["cost_known"] is True
    assert gu["input_cost_usd"] == pytest.approx(20_000 * 3e-6)
    assert gu["cache_read_cost_usd"] == pytest.approx(80_000 * 0.15e-6)
    assert gu["cache_cost_usd"] == pytest.approx(80_000 * 0.15e-6)
    assert gu["output_cost_usd"] == pytest.approx(2_000 * 15e-6)
    assert gu["cost_usd"] == pytest.approx(20_000 * 3e-6 + 80_000 * 0.15e-6 + 2_000 * 15e-6)
