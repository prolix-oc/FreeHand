"""Regression tests for desktop and mobile web navigation fixes."""
from __future__ import annotations

from pathlib import Path
import shutil
import subprocess

import pytest

from freehand import server


def test_mobile_subagent_and_timeline_navigation_via_node():
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    web_dir = Path(server.__file__).parent / "web"
    harness = Path(__file__).parent / "web_mobile_navigation.js"
    proc = subprocess.run([node, str(harness), str(web_dir)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_web_navigation_overlay_history_and_mobile_css_invariants():
    web_dir = Path(server.__file__).parent / "web"
    app_js = (web_dir / "app.js").read_text(encoding="utf-8")
    app_css = (web_dir / "app.css").read_text(encoding="utf-8")
    sub_css = (web_dir / "subagents.css").read_text(encoding="utf-8")
    wb_js = (web_dir / "workbench.js").read_text(encoding="utf-8")

    # Mobile full-screen drawer marks <main> inert and type-to-composer skips #drawer and #side.
    assert 'document.querySelector("main").inert = overlay || drawerOverlay;' in app_js
    assert '!active?.closest(".pop, #drawer, #side")' in app_js

    # popMenu clamps to visualViewport so menus stay visible above mobile keyboards.
    assert "const vv = window.visualViewport;" in app_js
    assert "const vBottom = vTop + (vv ? Math.round(vv.height) : innerHeight);" in app_js

    # Sidebar keyboard navigation traverses expanded subagent rows too.
    assert '$("sessions").querySelectorAll(".row, .sub-side-tree .sub-node")' in app_js

    # Command palette and sidebar Settings buttons dismiss mobile sidebar overlay.
    assert 'const closeMobileSide = () => {' in app_js
    assert 'if (item.run !== filterSessions && app.classList.contains("nav"))' in app_js

    # History handling preserves search params, avoids duplicate hashchange pushes, and dismisses mobile overlays.
    assert 'const url = location.pathname + location.search;' in app_js
    assert 'openSession(id, false, undefined, true)' in app_js
    assert 'window.addEventListener("popstate"' in app_js
    assert 'freehandOverlay' in app_js

    # Activity same-session tap closes mobile drawer and supports Space; Settings Open/Restore closes dialog.
    assert '(event.key === "Enter" || event.key === " ") && event.target === card' in wb_js
    assert 'if (s.id === view.session) {' in wb_js
    assert wb_js.count('if (dlg?.open) dlg.close();') >= 2

    # Mobile CSS handles keyboard-open fixed overlays, timeline clearance, safe areas, and compact subagent header.
    assert "html.keyboard-open #side," in app_css
    assert "main:has(.timeline:not([hidden])) :is(#log, #dock) { padding-left: 34px; }" in app_css
    assert "env(safe-area-inset-top)" in app_css
    assert "env(safe-area-inset-bottom)" in app_css
    assert ".subagents-chip .sub-chip-word { display: none; }" in sub_css
    assert "#crumb .crumb-mid { display: none; }" in sub_css
