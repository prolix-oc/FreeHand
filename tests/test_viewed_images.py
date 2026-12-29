"""Viewed context images: runtime blob capture, API route, web UI thumbnails, and hybrid terminal rendering."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import re
import threading
import urllib.error
import urllib.request

import pytest
from rich.console import Console

from fake_providers import FakeChat
from fakes import make_session, transcript
from freehand import control, server, session, term_images, tui, ui
from freehand.runtime import imagefiles
from freehand.runtime.agent import Agent, image_payload, viewed_images
from test_anthropic_images import GIF, JPEG, PNG, WEBP
import test_web_e2e as e2e
from test_server import Client


class _DummyOutput:
    def __init__(self) -> None:
        self.writes: list[str] = []
        self.flushed = 0

    def write_raw(self, data: str) -> None:
        self.writes.append(data)

    def flush(self) -> None:
        self.flushed += 1


def _make_png(width: int = 8, height: int = 6, color: tuple[int, int, int, int] = (200, 60, 80, 255)) -> bytes:
    from PIL import Image
    img = Image.new("RGBA", (width, height), color)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def _make_large_png(width: int = 80, height: int = 60) -> bytes:
    import os
    from PIL import Image
    img = Image.frombytes("RGBA", (width, height), os.urandom(width * height * 4))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


# ---- runtime: image_dims, blob_path, read_blob, store_viewed, Agent._enrich_viewed ------------------------------ #
def test_image_dims_covers_png_gif_jpeg_webp_and_invalid():
    assert imagefiles.image_dims(PNG) is not None
    assert imagefiles.image_dims(GIF) is not None
    assert imagefiles.image_dims(JPEG) is not None
    assert imagefiles.image_dims(WEBP) is not None
    assert imagefiles.image_dims(b"") is None
    assert imagefiles.image_dims(b"\x89PNG\r\n\x1a\nshort") is None
    assert imagefiles.image_dims(b"not an image") is None


def test_store_viewed_handles_data_local_file_url_frozen_and_rejects_bad(tmp_path):
    home = tmp_path / "home"
    work = tmp_path / "work"
    home.mkdir()
    work.mkdir()
    shot = work / "shot.png"
    shot.write_bytes(PNG)
    digest = hashlib.sha256(PNG).hexdigest()

    # Local path
    res = imagefiles.store_viewed(home, "shot.png", work)
    assert res == (digest, PNG, "image/png")
    assert (home / imagefiles.DIRECTORY / digest).read_bytes() == PNG

    # file:// URL
    assert imagefiles.store_viewed(home, shot.as_uri(), work) == (digest, PNG, "image/png")

    # data: URL with whitespace
    b64 = base64.encodebytes(PNG).decode("ascii")
    assert imagefiles.store_viewed(home, "data:image/png;base64," + b64, work) == (digest, PNG, "image/png")

    # Already frozen ref
    assert imagefiles.store_viewed(home, imagefiles.PREFIX + digest, work) == (digest, PNG, "image/png")

    # Invalid / incomplete / remote / outside-root rejected cleanly
    assert imagefiles.store_viewed(home, "data:image/png;base64,iVBORw0KGgo=", work) is None
    assert imagefiles.store_viewed(home, "https://example.com/a.png", work) is None
    assert imagefiles.store_viewed(home, "file:///etc/freehand-outside.png", work) is None

    # Symlink rejected
    link_digest = "a" * 64
    (home / imagefiles.DIRECTORY / link_digest).symlink_to(shot)
    assert imagefiles.read_blob(home, link_digest) is None

    # Tampered blob rejected
    bad_digest = "b" * 64
    (home / imagefiles.DIRECTORY / bad_digest).write_bytes(PNG)
    assert imagefiles.read_blob(home, bad_digest) is None


def test_agent_enriches_viewed_images_for_local_data_and_gemini_parts(tmp_path):
    srv = FakeChat([{"content": "ok"}])
    try:
        h = make_session(tmp_path, srv.url, provider="openai-chat", auth="none")
        a = Agent(h)
        a.start()
        a.items = [{"role": "user", "content": "hi"}]
        a.save_transcript()
        events: list[tuple[str, dict]] = []
        a.observer = lambda k, d: events.append((k, d))

        shot = tmp_path / "work" / "ui.png"
        shot.write_bytes(PNG)
        b64 = base64.b64encode(GIF).decode("ascii")
        png_digest = hashlib.sha256(PNG).hexdigest()
        gif_digest = hashlib.sha256(GIF).hexdigest()

        items = transcript(h) + [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "ui.png"}},
                {"inlineData": {"mimeType": "image/gif", "data": b64}},
                {"type": "input_image", "image_url": "data:image/png;base64,iVBORw0KGgo="},
            ],
        }]
        (h / "transcript.json").write_text(json.dumps({"items": items}))
        a.load_transcript_if_edited(when="mid-turn")

        edits = [d for k, d in events if k == "transcript_edit"]
        assert len(edits) == 1
        viewed = edits[0]["viewed"]
        assert len(viewed) == 3
        assert viewed[0]["blob"] == png_digest and viewed[0]["mime"] == "image/png"
        assert viewed[1]["blob"] == gif_digest and viewed[1]["mime"] == "image/gif"
        assert "blob" not in viewed[2]  # synthetic/incomplete data URL ignored gracefully
        assert (h / imagefiles.DIRECTORY / png_digest).read_bytes() == PNG
        assert (h / imagefiles.DIRECTORY / gif_digest).read_bytes() == GIF

        # Control event forwards only valid blob entries and keeps note intact.
        ev = control.edit_event(edits[0], False)
        assert ev["type"] == "context_edit" and ev["viewed"] is True
        assert [img["blob"] for img in ev["images"]] == [png_digest, gif_digest]

        # Legacy entry without blobs omits images key.
        legacy = control.edit_event({"viewed": [{"kb": 12, "w": 100, "h": 50}]}, False)
        assert legacy == {"type": "context_edit", "viewed": True, "note": "1 image · 100×50"}

        # Gemini parts recognized by viewed_images / image_payload.
        gemini_part = {"inlineData": {"mimeType": "image/gif", "data": b64}}
        assert image_payload(gemini_part) == "data:image/gif;base64," + b64
        assert viewed_images([], [{"role": "user", "parts": [gemini_part]}]) is not None
        ref = imagefiles.PREFIX + png_digest
        assert image_payload({"fileData": {"fileUri": ref}}) == ref
    finally:
        srv.close()


# ---- server: /api/sessions/<id>/image-blobs/<digest> ------------------------------------------------------------ #
def test_server_serves_image_blobs_with_ticket_and_rejects_invalid_names(tmp_path):
    client = Client(tmp_path)
    try:
        session.set_trust(client.hub.cwd, True)
        c = client.hub.create(client.hub.cwd)
        sid = c.dir.name
        stored = imagefiles.store_viewed(c.dir, "data:image/png;base64," + base64.b64encode(PNG).decode(), c.cwd)
        assert stored is not None
        digest = stored[0]

        # Create a reply-* file and a symlink in image-blobs to confirm neither is served.
        reply_name = "reply-1-" + digest
        (c.dir / imagefiles.DIRECTORY / reply_name).write_bytes(PNG)
        bad_digest = "c" * 64
        target = tmp_path / "ext.png"
        target.write_bytes(PNG)
        (c.dir / imagefiles.DIRECTORY / bad_digest).symlink_to(target)

        ticket = client.hub.issue_ticket(f"/api/sessions/{sid}/")
        assert "image-blobs" in server.TICKET_ROUTES
        url = f"{client.base}/api/sessions/{sid}/image-blobs/{digest}?ticket={ticket}"
        with urllib.request.urlopen(url, timeout=10) as resp:
            assert resp.status == 200
            assert resp.read() == PNG
            assert resp.headers["Content-Type"] == "image/png"
            assert any("immutable" in v for v in resp.headers.get_all("Cache-Control") or [])

        for bad in (reply_name, bad_digest, "not-a-digest", "d" * 64):
            bad_url = f"{client.base}/api/sessions/{sid}/image-blobs/{bad}?ticket={ticket}"
            with pytest.raises(urllib.error.HTTPError) as exc:
                urllib.request.urlopen(bad_url, timeout=10)
            assert exc.value.code == 404
    finally:
        client.httpd.shutdown()
        client.httpd.server_close()


# ---- terminal: term_images + ScreenLog + Renderer --------------------------------------------------------------- #
def test_detect_protocol_and_layout():
    assert term_images.detect_protocol(is_tty=False, color_system="truecolor", env={"KITTY_WINDOW_ID": "1"}) == "off"
    assert term_images.detect_protocol(is_tty=True, color_system="truecolor", env={"KITTY_WINDOW_ID": "1"}) == "kitty"
    assert term_images.detect_protocol(is_tty=True, color_system="truecolor",
                                       env={"TERM_PROGRAM": "ghostty"}) == "kitty"
    assert term_images.detect_protocol(is_tty=True, color_system="truecolor",
                                       env={"TERM_PROGRAM": "WezTerm"}) == "kitty"
    assert term_images.detect_protocol(is_tty=True, color_system="truecolor",
                                       env={"TERM_PROGRAM": "iTerm.app"}) == "iterm"
    assert term_images.detect_protocol(is_tty=True, color_system="truecolor",
                                       env={"LC_TERMINAL": "iTerm2"}) == "iterm"
    assert term_images.detect_protocol(is_tty=True, color_system="truecolor",
                                       env={"KITTY_WINDOW_ID": "1", "TMUX": "/tmp/tmux"}) == "halfblock"
    assert term_images.detect_protocol(is_tty=True, color_system="256", env={}) == "halfblock"
    assert term_images.detect_protocol(is_tty=True, color_system=None, env={}) == "off"
    assert term_images.detect_protocol(is_tty=True, color_system=None,
                                       env={"FREEHAND_TERM_IMAGES": "kitty"}) == "kitty"
    assert term_images.detect_protocol(is_tty=True, color_system="truecolor",
                                       env={"FREEHAND_TERM_IMAGES": "off", "KITTY_WINDOW_ID": "1"}) == "off"

    # Aspect-ratio fit and tiny-icon cap.
    cols, rows = term_images.fit_cells(1400, 954, 72, 18, cell_aspect=0.5)
    assert rows == 18 and 50 <= cols <= 56
    pcols, prows = term_images.fit_cells(400, 900, 72, 18, cell_aspect=0.5)
    assert prows == 18 and pcols == 16
    wcols, wrows = term_images.fit_cells(1200, 200, 72, 18, cell_aspect=0.5)
    assert wcols == 72 and wrows == 6
    _tcols, trows = term_images.fit_cells(32, 32, 72, 18, cell_aspect=0.5)
    assert trows <= 2

    # Multiple images pack side by side when wide and wrap when narrow.
    packed = term_images.layout_items([(400, 300), (400, 300)], avail=80, max_rows=10)
    assert len(packed) == 1 and len(packed[0]) == 2 and packed[0][1][1] > packed[0][0][2]
    wrapped = term_images.layout_items([(800, 200), (800, 200)], avail=25, max_rows=10)
    assert len(wrapped) == 2


def test_halfblock_rows_render_exact_dimensions():
    png = _make_png(20, 16, (255, 0, 0, 128))
    rows = term_images.halfblock_rows(png, cols=10, rows=4, bg_hex="#18181B")
    assert rows is not None and len(rows) == 4
    for segs in rows:
        text = "".join(s.text for s in segs)
        assert len(text) == 10 and set(text) == {"▀"}


def test_kitty_chunking_overlay_crop_scroll_and_clear():
    png = _make_large_png(120, 80)
    seq = term_images.kitty_transmit(7, png)
    assert seq.startswith("\x1b_Ga=t,f=100,i=7,q=2,m=1;")
    assert "m=0;" in seq and seq.endswith("\x1b\\")

    log = tui.ScreenLog()
    overlay = term_images.ImageOverlay("kitty")
    log.overlay = overlay
    img_id = overlay.register("1" * 64, png, (120, 80))
    # Build 6 rows of placeholder markers.
    log.lines = [f"\x1b]7777;fhimg:{img_id}:{r}:4:20:6\x07 │  {' ' * 20}" for r in range(6)] + [""]
    # ScreenLog strips private OSC markers from plain text and search.
    assert "7777" not in log.plain(0) and "fhimg" not in log.plain(0)
    assert term_images.strip_markers("\x1b]8;;file:///a\x07hi\x1b]8;;\x07" + log.lines[0]).startswith("\x1b]8;;")

    out = _DummyOutput()
    # Clip top 2 rows (rows 2..5 visible at screen_y 0..3).
    log.top, log.height, log.offset = 2, 4, 0
    overlay.sync(out, log)
    assert len(out.writes) == 1
    first = out.writes[0]
    assert f"a=t,f=100,i={img_id},q=2" in first
    assert f"a=p,i={img_id},p=1,x=0,y=" in first and ",c=20,r=4,C=1,q=2" in first
    assert "\x1b[1;5H" in first

    # Repeat sync with same viewport: zero extra writes.
    overlay.sync(out, log)
    assert len(out.writes) == 1

    # Scroll with offset > 0: bottom banner row must be excluded from placement.
    log.top, log.height, log.offset = 0, 5, 1
    overlay.sync(out, log)
    assert len(out.writes) == 2
    assert ",c=20,r=4,C=1,q=2" in out.writes[1]  # row 4 covered by banner -> only rows 0..3 placed

    # Scroll completely past image: deletes placement without freeing cached upload.
    log.lines = ["plain"] * 5 + [""]
    log.top, log.height, log.offset = 0, 5, 0
    overlay.sync(out, log)
    assert f"a=d,d=i,i={img_id},q=2" in out.writes[-1]
    assert img_id in overlay._uploaded

    # Scroll back: re-places WITHOUT re-transmitting image data.
    log.lines = [f"\x1b]7777;fhimg:{img_id}:{r}:4:20:6\x07 │  {' ' * 20}" for r in range(6)] + [""]
    log.top, log.height, log.offset = 0, 6, 0
    overlay.sync(out, log)
    assert "a=t," not in out.writes[-1] and "a=p," in out.writes[-1]

    # invalidate_placements forces re-upload (e.g. Ctrl-L).
    overlay.invalidate_placements()
    overlay.sync(out, log)
    assert "a=t," in out.writes[-1]

    # clear(free=True) emits full clear-and-free.
    overlay.clear(out, free=True)
    assert out.writes[-1] == term_images.KITTY_CLEAR_ALL


def test_iterm_overlay_only_places_unclipped_and_signals_reset():
    png = _make_png(20, 12)
    log = tui.ScreenLog()
    overlay = term_images.ImageOverlay("iterm")
    log.overlay = overlay
    img_id = overlay.register("2" * 64, png, (20, 12))
    log.lines = [f"\x1b]7777;fhimg:{img_id}:{r}:4:10:4\x07 │  {' ' * 10}" for r in range(4)] + [""]
    out = _DummyOutput()

    # Clipped: skipped (underlying half-block rows show instead).
    log.top, log.height, log.offset = 1, 3, 0
    overlay.sync(out, log)
    assert out.writes == [] and not overlay.needs_reset(log)

    # Unclipped: placed once.
    log.top, log.height, log.offset = 0, 4, 0
    overlay.sync(out, log)
    assert len(out.writes) == 1 and "\x1b]1337;File=inline=1;" in out.writes[0]
    assert not overlay.needs_reset(log)

    # Scrolled away: needs_reset becomes True so stale pixel rect is wiped before next render.
    log.offset = 1
    assert overlay.needs_reset(log)


def test_renderer_images_viewed_renders_block_only_with_tty_and_valid_blob(tmp_path, monkeypatch):
    monkeypatch.setenv("FREEHAND_TERM_IMAGES", "halfblock")
    home = tmp_path / "session"
    home.mkdir()
    b64 = base64.b64encode(_make_png(24, 16)).decode()
    stored = imagefiles.store_viewed(home, "data:image/png;base64," + b64, tmp_path)
    assert stored is not None
    digest = stored[0]

    # TTY console with valid blob renders half-block lines below header.
    log = tui.ScreenLog()
    tty_console = Console(file=log, force_terminal=True, color_system="truecolor", width=60, highlight=False)
    r = ui.Renderer(tty_console)
    r.session_dir = home
    r.images_viewed({"viewed": [{"blob": digest, "kb": 1, "w": 24, "h": 16}]})
    joined = "\n".join(log.lines)
    plain = re.sub(r"\x1b\[[0-9;]*m", "", joined)
    assert "◉ Viewed 1 image · 24×16" in plain
    assert "▀" in joined

    # Non-TTY console prints only header text.
    buf = io.StringIO()
    plain_r = ui.Renderer(Console(file=buf, force_terminal=False, width=60, highlight=False))
    plain_r.session_dir = home
    plain_r.images_viewed({"viewed": [{"blob": digest, "kb": 1, "w": 24, "h": 16}]})
    assert "◉ Viewed 1 image · 24×16" in buf.getvalue()
    assert "▀" not in buf.getvalue()


@pytest.mark.browser
def test_web_viewed_note_renders_thumbnails_and_opens_lightbox(tmp_path, isolated_home, chrome_binary):
    page = e2e.CDPPage(chrome_binary)
    httpd, hub = server.make_server(tmp_path, 0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        session.set_trust(hub.cwd, True)
        c = hub.create(hub.cwd)
        sid = c.dir.name
        png = _make_png(32, 24, (40, 180, 220, 255))
        stored = imagefiles.store_viewed(c.dir, "data:image/png;base64," + base64.b64encode(png).decode(), c.cwd)
        assert stored is not None
        digest = stored[0]
        missing = "e" * 64

        page.navigate(server.address(httpd, hub))
        page.wait_for("Boolean(view.overview)")
        page.eval(f"openSession({json.dumps(sid)})")
        page.wait_for(f"view.session === {json.dumps(sid)}")
        ev = {
            "type": "context_edit",
            "viewed": True,
            "note": "2 images · 32×24",
            "images": [
                {"blob": digest, "w": 32, "h": 24, "kb": 1, "mime": "image/png"},
                {"blob": missing, "w": 10, "h": 10, "kb": 1, "mime": "image/png"},
            ],
        }
        page.eval(f"drawHistory([{json.dumps(ev)}])")
        page.wait_for(
            "document.querySelectorAll('.note.viewed .pics img').length === 1"
            " && document.querySelector('.note.viewed .pics img').naturalWidth === 32"
        )
        page.eval("document.querySelector('.note.viewed .pics img').click()")
        page.wait_for(
            "Boolean(document.querySelector('dialog.picture[open] .picture-stage img')?.naturalWidth === 32)"
        )
        assert not page.exceptions
    finally:
        page.close()
        httpd.shutdown()
        httpd.server_close()
