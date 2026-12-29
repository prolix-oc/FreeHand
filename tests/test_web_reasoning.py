"""Reasoning traces render in the web conversation when supplied, without affecting status or terminal settings."""
from __future__ import annotations

import json

import pytest

import browser_ui as ui
import test_web_timeline as timeline
from freehand import session

page = timeline.page


@pytest.mark.parametrize("legacy_setting", [None, "full", "titles", "off"])
def test_live_reasoning_renders_without_overriding_status_regardless_of_old_preferences(page, legacy_setting):
    if legacy_setting is not None:
        session.save_setting("show_thinking", legacy_setting)
    before = session.read_settings()
    page.eval("loadOverview().then(() => true)")
    page.eval("setState({busy:true,model:'fake',project:null}); show({type:'user',text:'Check tests',n:0}); "
              "show({type:'model_call'}); show({type:'reasoning',delta:'**Reasoning title**\\n\\n'}); "
              "show({type:'reasoning',delta:'Checking setup.'}); show({type:'block_end'})")
    assert page.eval("document.querySelectorAll('.say.think').length") == 1
    assert page.eval("document.querySelector('.say.think').open") is True
    assert page.eval("document.querySelector('.say.think > summary').textContent") == "The model's thinking"
    assert "Reasoning title" in page.eval("document.querySelector('.say.think .think-body').textContent")
    assert page.eval("Boolean(document.querySelector('.say.think strong'))")
    assert "Checking setup." in page.eval("document.querySelector('.say.think .think-body').textContent")
    assert page.eval("document.querySelector('.turn.live > summary').textContent").startswith("Thinking")

    page.eval("show({type:'tool_start',name:'bash',args:{command:'pytest -q',description:'检查回归测试'}}); "
              "show({type:'tool_end',ok:true,status:'0.01s',output:'All tests passed'}); "
              "show({type:'model_call'}); show({type:'reasoning',delta:'Summarizing results.'}); "
              "show({type:'text',delta:'The tests passed.'}); show({type:'block_end'}); "
              "show({type:'turn_end',status:'replied',summary:''})")
    assert page.eval("document.querySelectorAll('.say.think').length") == 2
    assert page.eval("document.querySelector('.say.think').closest('.turn') !== null")
    assert page.eval("document.querySelectorAll('.say:not(.think)').length") == 1
    assert page.eval("document.querySelector('.say:not(.think)').textContent").startswith("The tests passed.")
    assert page.eval("Boolean(document.querySelector('.say:not(.think) .foot'))")
    assert page.eval("document.querySelector('.say.think .foot') === null")
    assert page.eval("document.querySelector('.say.think .copy-all') === null")
    ui.click(page, ".turn > summary")
    assert page.eval("document.querySelector('.step .cmd').textContent") == "检查回归测试"
    assert page.eval("document.querySelectorAll('.turn .say.think .think-body')[1].textContent.trim()") == (
        "Summarizing results."
    )
    assert session.read_settings() == before


def test_reasoning_rolls_back_on_retry_and_error_and_ignores_whitespace_only(page):
    page.eval("setState({busy:true,model:'fake',project:null}); show({type:'user',text:'Run',n:0}); "
              "show({type:'model_call'}); show({type:'reasoning',delta:'   \\n\\t  '}); show({type:'block_end'}); "
              "show({type:'reasoning',delta:'Committed thought.'}); show({type:'block_end'}); "
              "show({type:'tool_start',name:'bash',args:{command:'echo ok'}}); "
              "show({type:'tool_end',ok:true,status:'0.01s',output:'ok'}); "
              "show({type:'model_call'}); show({type:'reasoning',delta:'Failed attempt thought.'}); "
              "show({type:'retry',attempt:1,max_retries:3,wait_s:1,reason:'HTTP 500'}); "
              "show({type:'model_call'}); show({type:'reasoning',delta:'Error call thought.'}); "
              "show({type:'block_end'}); show({type:'turn_end',status:'error',summary:'boom'})")
    thoughts = page.eval("[...document.querySelectorAll('.say.think .think-body')].map(n => n.textContent.trim())")
    assert thoughts == ["Committed thought."]


def test_history_renders_thoughts_in_order_with_and_without_tools(page):
    with_tools = [
        {"type": "user", "text": "Check tests", "n": 0},
        {"type": "thought", "text": "**First thought**\nInspecting suite."},
        {"type": "tool", "name": "bash", "args": {"command": "pytest -q", "description": "Run tests"},
         "ok": True, "done": True, "output": "All tests passed", "status": "0.1s"},
        {"type": "thought", "text": "   "},
        {"type": "thought", "text": "Second thought."},
        {"type": "assistant", "text": "Tests pass."},
        {"type": "turn_end", "status": "replied", "summary": ""},
        {"type": "user", "text": "Why?", "n": 1},
        {"type": "thought", "text": "No tool needed here."},
        {"type": "assistant", "text": "Because everything is green."},
        {"type": "turn_end", "status": "replied", "summary": ""},
    ]
    page.eval(f"drawHistory({json.dumps(with_tools)})")
    # Turn 1 has tools: thoughts fold chronologically with the tool step inside .turn.
    ui.click(page, ".turn > summary")
    children = page.eval("[...document.querySelector('.turn > .body').children].map(n => n.className)")
    assert children == ["say think", "work cmds", "say think"]
    assert page.eval("document.querySelectorAll('.turn .say.think .think-body')[0].textContent").startswith(
        "First thought"
    )
    assert page.eval("document.querySelectorAll('.turn .say.think .think-body')[1].textContent.trim()") == (
        "Second thought."
    )
    assert page.eval("document.querySelector('.step .cmd').textContent") == "Run tests"
    ui.click(page, "[data-kind=tool] > summary")
    assert page.eval("document.querySelector('.raw-command').textContent") == "pytest -q"
    assert page.eval("document.querySelector('.tool-output').textContent") == "All tests passed"
    # Turn 2 has no tools: thought stays visible right above the final answer, without answer footer.
    assert page.eval("document.querySelectorAll('#log > .say.think').length") == 1
    assert page.eval("document.querySelector('#log > .say.think .think-body').textContent.trim()") == (
        "No tool needed here."
    )
    assert page.eval("document.querySelector('#log > .say.think .foot') === null")
    assert page.eval("[...document.querySelectorAll('.say:not(.think)')].at(-1).textContent"
                     ".startsWith('Because everything is green.')")

    # Each thinking block collapses and expands independently without closing its enclosing turn.
    assert page.eval("[...document.querySelectorAll('.say.think')].every(n => n.open)") is True
    page.eval("document.querySelectorAll('.turn .say.think > summary')[0].click()")
    assert page.eval("[...document.querySelectorAll('.say.think')].map(n => n.open)") == [False, True, True]
    assert page.eval("document.querySelector('.turn').open") is True
    assert page.eval("document.querySelectorAll('.turn .say.think .think-body')[0].checkVisibility()") is False
    assert page.eval("document.querySelectorAll('.turn .say.think')[0].getBoundingClientRect().height") == (
        page.eval("document.querySelectorAll('.turn .say.think > summary')[0].getBoundingClientRect().height")
    )
    assert page.eval("document.querySelectorAll('.turn .say.think .think-body')[1].checkVisibility()") is True

    page.eval("document.querySelector('#log > .say.think > summary').click()")
    assert page.eval("[...document.querySelectorAll('.say.think')].map(n => n.open)") == [False, True, False]

    page.eval("document.querySelectorAll('.turn .say.think > summary')[0].click()")
    assert page.eval("[...document.querySelectorAll('.say.think')].map(n => n.open)") == [True, True, False]
    assert page.eval("document.querySelectorAll('.turn .say.think .think-body')[0].checkVisibility()") is True
    assert page.eval("document.querySelectorAll('.turn .say.think')[0].getBoundingClientRect().height") > (
        page.eval("document.querySelectorAll('.turn .say.think > summary')[0].getBoundingClientRect().height")
    )


def test_collapsing_live_thinking_block_catches_up_and_stays_collapsed_after_fold(page):
    page.call("Emulation.setEmulatedMedia", {
        "features": [{"name": "prefers-reduced-motion", "value": "no-preference"}]
    })
    burst = "word " * 240 + "THE END"
    page.eval(f"setState({{busy:true,model:'fake',project:null}}); show({{type:'user',text:'Run',n:0}}); "
              f"show({{type:'model_call'}}); show({{type:'reasoning',delta:{json.dumps(burst)}}})")
    page.wait_for("Boolean(document.querySelector('.say.think > summary'))")
    ui.click(page, ".say.think > summary")
    assert page.eval("document.querySelector('.say.think').open") is False
    page.wait_for("document.querySelector('.say.think .think-body').textContent.includes('THE END')")
    page.eval("show({type:'block_end'}); "
              "show({type:'tool_start',name:'bash',args:{command:'echo ok'}}); "
              "show({type:'tool_end',ok:true,status:'0.01s',output:'ok'}); "
              "show({type:'model_call'}); show({type:'reasoning',delta:'Second live thought.'}); "
              "show({type:'text',delta:'Done.'}); show({type:'block_end'}); "
              "show({type:'turn_end',status:'replied',summary:''})")
    assert page.eval("document.querySelector('.say.think').open") is False
    ui.click(page, ".turn > summary")
    assert page.eval("[...document.querySelectorAll('.turn .say.think')].map(n => n.open)") == [False, True]
    assert page.eval("document.querySelectorAll('.turn .say.think .think-body')[0].textContent") == burst
    assert page.eval("document.querySelectorAll('.turn .say.think .think-body')[1].textContent.trim()") == (
        "Second live thought."
    )


def test_thinking_summary_translates_without_translating_thought_text(page):
    events = [
        {"type": "user", "text": "Why?", "n": 0},
        {"type": "thought", "text": "Reasoning prose stays verbatim."},
        {"type": "assistant", "text": "Answer."},
        {"type": "turn_end", "status": "replied", "summary": ""},
    ]
    page.eval(f"drawHistory({json.dumps(events)})")
    page.eval("freehandLanguage('zh')")
    page.wait_for("document.querySelector('.say.think > summary').textContent === '模型的思考过程'")
    assert page.eval("document.querySelector('.say.think .think-body').textContent.trim()") == (
        "Reasoning prose stays verbatim."
    )
    page.eval("freehandLanguage('de')")
    page.wait_for("document.querySelector('.say.think > summary').textContent === 'Gedankengang des Modells'")
    page.eval("freehandLanguage('en')")
    page.wait_for("document.querySelector('.say.think > summary').textContent === \"The model's thinking\"")
    assert page.eval("document.querySelector('.say.think .think-body').textContent.trim()") == (
        "Reasoning prose stays verbatim."
    )


def test_general_still_does_not_offer_reasoning_display_controls(page):
    page.eval("view.overview.ready = true; void openSettings('defaults')")
    page.wait_for("Boolean(document.querySelector('.progress-setting'))")
    assert "The model's thinking" not in page.eval("document.querySelector('#dialog .pane').textContent")
    assert "As text, as a title" not in page.eval("document.querySelector('#dialog .pane').textContent")
    assert page.eval("document.querySelector('.suggestion-setting') !== null")
