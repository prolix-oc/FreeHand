"""Tests for mobile popover keyboard preservation and Settings model/connection assignment."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from freehand import server


@pytest.mark.parametrize("mode", [
    "touch_watch_menu",
    "desktop_watch_menu",
    "settings_assign_chat_model",
    "pick_project",
])
def test_mobile_picker_and_settings_js(mode):
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    web = Path(server.__file__).parent / "web"
    result = subprocess.run(
        [node, str(Path(__file__).with_name("web_mobile_picker.js")), mode,
         str(web / "app.js"), str(web / "workbench.js")],
        capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, result.stderr + result.stdout


def test_mobile_css_keeps_touch_reveal_actions_visible_and_anchors_welcome_popovers():
    css = (Path(server.__file__).parent / "web" / "app.css").read_text(encoding="utf-8")
    assert "dialog.settings .card .reveal { opacity: 1; }" in css
    assert "body:has(> .pop) main:has(#log > .welcome) #dock { margin-bottom: 0; }" in css
    assert "dialog.settings .chat-model-card" in css
