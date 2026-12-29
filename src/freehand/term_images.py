"""Terminal image rendering: Kitty/iTerm2 native graphics with Unicode half-block fallback."""
from __future__ import annotations

import base64
import io
import os
import re
import sys
import threading
from pathlib import Path
from typing import Any, Mapping

from rich.color import Color
from rich.console import Console, ConsoleOptions, RenderResult
from rich.segment import Segment
from rich.style import Style

from freehand.runtime import imagefiles

MARKER_PREFIX = "\x1b]7777;fhimg:"
MARKER_RE = re.compile(r"\x1b\]7777;fhimg:(\d+):(\d+):(\d+):(\d+):(\d+)\x07")
KITTY_CLEAR_ALL = "\x1b_Ga=d,d=A,q=2\x1b\\"
KITTY_CHUNK = 4096
MAX_PIXELS = 40_000_000
MAX_UPLOAD_DIM = 1600
ITERM_RAW_MAX = 1_000_000
MAX_COLS = 72
MAX_ROWS = 18
GAP = 2


def strip_markers(text: str) -> str:
    """Remove private image-slot OSC markers before writing lines to normal scrollback."""
    return MARKER_RE.sub("", text)


def detect_protocol(*, is_tty: bool, color_system: str | None = None,
                    env: Mapping[str, str] | None = None) -> str:
    """Choose 'kitty', 'iterm', 'halfblock', or 'off' for terminal inline images."""
    e = os.environ if env is None else env
    override = (e.get("FREEHAND_TERM_IMAGES") or "").strip().lower()
    aliases = {"kitty": "kitty", "iterm": "iterm", "iterm2": "iterm", "halfblock": "halfblock",
               "half": "halfblock", "off": "off", "none": "off", "0": "off"}
    if override in aliases:
        return aliases[override]
    if not is_tty:
        return "off"
    has_color = color_system in ("truecolor", "256")
    # Multiplexers swallow or mangle raw graphics escapes unless passthrough is explicitly configured.
    if e.get("TMUX") or e.get("STY"):
        return "halfblock" if has_color else "off"
    term_program = e.get("TERM_PROGRAM", "").lower()
    term = e.get("TERM", "").lower()
    if (e.get("KITTY_WINDOW_ID") or e.get("GHOSTTY_RESOURCES_DIR")
            or term_program in ("kitty", "ghostty", "wezterm")
            or term in ("xterm-kitty", "xterm-ghostty")):
        return "kitty"
    if term_program == "iterm.app" or e.get("LC_TERMINAL", "").lower() == "iterm2":
        return "iterm"
    return "halfblock" if has_color else "off"


def cell_aspect_ratio() -> float:
    """Terminal cell width/height ratio from TIOCGWINSZ, defaulting to a 1:2 monospace cell."""
    if sys.platform == "win32":
        return 0.5
    try:
        import fcntl
        import struct
        import termios
        if not sys.stdout.isatty():
            return 0.5
        packed = fcntl.ioctl(sys.stdout.fileno(), termios.TIOCGWINSZ, b"\x00" * 8)
        rows, cols, xpx, ypx = struct.unpack("HHHH", packed)
        if rows > 0 and cols > 0 and xpx > 0 and ypx > 0:
            ratio = (xpx / cols) / (ypx / rows)
            if 0.25 <= ratio <= 1.0:
                return ratio
    except (OSError, ValueError, ImportError):
        pass
    return 0.5


def fit_cells(width: int, height: int, max_cols: int, max_rows: int, cell_aspect: float = 0.5) -> tuple[int, int]:
    """Fit an image of (width, height) pixels into at most (max_cols, max_rows) cells preserving aspect ratio."""
    max_cols = max(1, max_cols)
    max_rows = max(1, max_rows)
    if width <= 0 or height <= 0:
        return min(max_cols, 16), min(max_rows, 8)
    ratio = cell_aspect if 0.25 <= cell_aspect <= 1.0 else 0.5
    # Avoid blowing up tiny icons into full-height blocks.
    if width < 120 and height < 120:
        max_rows = min(max_rows, max(2, round(height / 20)))
    cols_for_h = (width / height) * (max_rows / ratio)
    if cols_for_h <= max_cols:
        rows = max_rows
        cols = max(1, round(cols_for_h))
    else:
        cols = max_cols
        rows = max(1, min(max_rows, round((height / width) * cols * ratio)))
    return cols, rows


def layout_items(dims: list[tuple[int, int]], avail: int, max_rows: int = MAX_ROWS,
                 cell_aspect: float = 0.5) -> list[list[tuple[int, int, int, int]]]:
    """Pack images left-to-right into visual rows. Returns rows of (index, col_offset, cols, rows)."""
    if not dims or avail < 6:
        return []
    count = len(dims)
    per_row = min(count, 3)
    target_w = min(MAX_COLS, avail)
    if count > 1 and avail >= 52:
        target_w = min(target_w, max(20, (avail - GAP * (per_row - 1)) // per_row))
    rows_out: list[list[tuple[int, int, int, int]]] = []
    current: list[tuple[int, int, int, int]] = []
    col = 0
    for idx, (w, h) in enumerate(dims):
        cols, rows = fit_cells(w, h, target_w, max_rows, cell_aspect)
        if current and col + GAP + cols > avail:
            rows_out.append(current)
            current = []
            col = 0
        offset = col + GAP if current else 0
        current.append((idx, offset, cols, rows))
        col = offset + cols
    if current:
        rows_out.append(current)
    return rows_out


def _pil_modules() -> tuple[Any, Any] | None:
    if sys.version_info < (3, 11):
        return None
    try:
        from PIL import Image, ImageOps
        return Image, ImageOps
    except ImportError:
        return None


def _open_rgba(data: bytes) -> Any | None:
    mods = _pil_modules()
    if mods is None:
        return None
    Image, ImageOps = mods
    try:
        with Image.open(io.BytesIO(data), formats=("PNG", "JPEG", "GIF", "WEBP")) as src:
            if src.width * src.height > MAX_PIXELS:
                return None
            return ImageOps.exif_transpose(src).convert("RGBA")
    except (OSError, SyntaxError, Image.DecompressionBombError):
        return None


def _parse_hex(value: str) -> tuple[int, int, int]:
    s = value.lstrip("#")
    if len(s) == 6:
        try:
            return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
        except ValueError:
            pass
    return (24, 24, 27)


def halfblock_rows(data: bytes, cols: int, rows: int, bg_hex: str = "#18181B") -> list[list[Segment]] | None:
    """Render *data* as *rows* rows of truecolor upper-half-block (`▀`) Rich segments, or None if unavailable."""
    mods = _pil_modules()
    if mods is None:
        return None
    Image, _ = mods
    rgba = _open_rgba(data)
    if rgba is None:
        return None
    target_h = max(2, rows * 2)
    target_w = max(1, cols)
    bg_r, bg_g, bg_b = _parse_hex(bg_hex)
    canvas = Image.new("RGBA", rgba.size, (bg_r, bg_g, bg_b, 255))
    canvas.alpha_composite(rgba)
    rgb = canvas.convert("RGB").resize((target_w, target_h), Image.Resampling.LANCZOS)
    pixels = rgb.load()
    out: list[list[Segment]] = []
    for r in range(rows):
        segs: list[Segment] = []
        y0, y1 = r * 2, r * 2 + 1
        run_top = pixels[0, y0]
        run_bot = pixels[0, y1]
        run_len = 1
        for x in range(1, target_w):
            top = pixels[x, y0]
            bot = pixels[x, y1]
            if top == run_top and bot == run_bot:
                run_len += 1
            else:
                style = Style(color=Color.from_rgb(*run_top), bgcolor=Color.from_rgb(*run_bot))
                segs.append(Segment("▀" * run_len, style))
                run_top, run_bot, run_len = top, bot, 1
        style = Style(color=Color.from_rgb(*run_top), bgcolor=Color.from_rgb(*run_bot))
        segs.append(Segment("▀" * run_len, style))
        out.append(segs)
    return out


def prepare_kitty_png(data: bytes, max_dim: int = MAX_UPLOAD_DIM) -> tuple[bytes, int, int] | None:
    """Convert/scale *data* to a PNG tuple (png_bytes, width, height) for Kitty f=100 uploads."""
    rgba = _open_rgba(data)
    if rgba is not None:
        mods = _pil_modules()
        assert mods is not None
        Image, _ = mods
        if rgba.width > max_dim or rgba.height > max_dim:
            rgba.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgba.save(buf, "PNG")
        return buf.getvalue(), rgba.width, rgba.height
    if imagefiles.image_mime(data) == "image/png":
        dims = imagefiles.image_dims(data)
        if dims is not None:
            return data, dims[0], dims[1]
    return None


def prepare_iterm_bytes(data: bytes, max_dim: int = MAX_UPLOAD_DIM) -> bytes:
    """Return raw bytes for small iTerm2 images, or a resized copy when oversized."""
    dims = imagefiles.image_dims(data)
    if len(data) <= ITERM_RAW_MAX and (dims is None or max(dims) <= max_dim):
        return data
    rgba = _open_rgba(data)
    if rgba is None:
        return data
    mods = _pil_modules()
    assert mods is not None
    Image, _ = mods
    if rgba.width > max_dim or rgba.height > max_dim:
        rgba.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    alpha = rgba.getchannel("A")
    has_alpha = alpha.getextrema()[0] < 255
    if has_alpha:
        rgba.save(buf, "PNG")
    else:
        rgba.convert("RGB").save(buf, "JPEG", quality=90)
    return buf.getvalue()


def kitty_transmit(img_id: int, png: bytes) -> str:
    """Encode a Kitty graphics transmit command split into <=4096-byte chunks with quiet mode (q=2)."""
    encoded = base64.b64encode(png).decode("ascii")
    chunks = [encoded[i:i + KITTY_CHUNK] for i in range(0, len(encoded), KITTY_CHUNK)] or [""]
    parts: list[str] = []
    for idx, chunk in enumerate(chunks):
        more = 1 if idx < len(chunks) - 1 else 0
        if idx == 0:
            parts.append(f"\x1b_Ga=t,f=100,i={img_id},q=2,m={more};{chunk}\x1b\\")
        else:
            parts.append(f"\x1b_Gm={more};{chunk}\x1b\\")
    return "".join(parts)


def kitty_place(img_id: int, *, src_x: int, src_y: int, src_w: int, src_h: int,
                cols: int, rows: int, placement_id: int = 1) -> str:
    """Encode a Kitty graphics placement with source-rect crop, quiet mode (q=2), and fixed cursor (C=1)."""
    return (f"\x1b_Ga=p,i={img_id},p={placement_id},x={src_x},y={src_y},w={src_w},h={src_h},"
            f"c={cols},r={rows},C=1,q=2\x1b\\")


def kitty_delete(img_id: int, *, free: bool = False) -> str:
    """Delete a Kitty placement (and free pixel data when *free* is True)."""
    return f"\x1b_Ga=d,d={'I' if free else 'i'},i={img_id},q=2\x1b\\"


def iterm_place(data: bytes, cols: int, rows: int) -> str:
    """Encode an iTerm2 OSC 1337 inline image fitted to the exact (cols, rows) rectangle."""
    b64 = base64.b64encode(data).decode("ascii")
    return f"\x1b]1337;File=inline=1;size={len(data)};width={cols};height={rows};preserveAspectRatio=0:{b64}\x07"


# (screen_y, screen_x, cols, vis_rows, first_vis, last_vis, total_rows)
Placement = tuple[int, int, int, int, int, int, int]


def visible_placements(lines: list[str], top: int, height: int, has_banner: bool) -> dict[int, Placement]:
    """Scan the visible slice of ScreenLog.lines and return each image's visible cell sub-rectangle."""
    if height <= 0:
        return {}
    limit = height - 1 if has_banner else height
    found: dict[int, list[tuple[int, int, int, int, int]]] = {}
    for screen_y in range(max(0, limit)):
        idx = top + screen_y
        if idx >= len(lines):
            break
        line = lines[idx]
        if MARKER_PREFIX not in line:
            continue
        for match in MARKER_RE.finditer(line):
            img_id, row, col, cols, total_rows = (int(g) for g in match.groups())
            found.setdefault(img_id, []).append((screen_y, row, col, cols, total_rows))
    out: dict[int, Placement] = {}
    for img_id, hits in found.items():
        hits.sort(key=lambda h: h[1])
        screen_y, first_vis, col, cols, total_rows = hits[0]
        last_vis = hits[-1][1]
        vis_rows = last_vis - first_vis + 1
        if cols > 0 and total_rows > 0 and vis_rows > 0:
            out[img_id] = (screen_y, col, cols, vis_rows, first_vis, last_vis, total_rows)
    return out


class ImageOverlay:
    """Tracks native terminal image slots registered in ScreenLog and syncs placements on render."""

    def __init__(self, protocol: str) -> None:
        self.protocol = protocol
        self.lock = threading.RLock()
        self._next_id = 1
        self._by_digest: dict[str, int] = {}
        self._entries: dict[int, tuple[str, bytes, tuple[int, int]]] = {}
        self._uploaded: set[int] = set()
        self._kitty_cache: dict[int, tuple[bytes, int, int]] = {}
        self._iterm_cache: dict[int, bytes] = {}
        self._active: dict[int, Placement] = {}

    def register(self, digest: str, data: bytes, dims: tuple[int, int]) -> int:
        with self.lock:
            existing = self._by_digest.get(digest)
            if existing is not None:
                return existing
            img_id = self._next_id
            self._next_id += 1
            self._by_digest[digest] = img_id
            self._entries[img_id] = (digest, data, dims)
            return img_id

    def can_display(self, data: bytes) -> bool:
        """True if this backend can render *data* (Kitty needs PNG or Pillow)."""
        if self.protocol == "kitty":
            return imagefiles.image_mime(data) == "image/png" or _pil_modules() is not None
        return self.protocol == "iterm"

    def _target(self, lines: list[str], top: int, height: int, has_banner: bool) -> dict[int, Placement]:
        vis = visible_placements(lines, top, height, has_banner)
        if self.protocol == "iterm":
            # OSC 1337 cannot crop source pixels; keep only fully unclipped images (clipped rows show half-blocks).
            return {k: v for k, v in vis.items() if v[4] == 0 and v[5] == v[6] - 1}
        return vis

    def needs_reset(self, log: Any) -> bool:
        """For iTerm2, wipe the screen before render when an active image moved, scrolled, or disappeared."""
        if self.protocol != "iterm":
            return False
        with self.lock:
            if not self._active:
                return False
            with log.lock:
                height = log.height
                if height <= 0:
                    return False
                count = log._count()
                end = max(0, count - log.offset)
                top = max(end - height, 0)
                target = self._target(log.lines[:end], top, height, bool(log.offset))
            return target != self._active

    def invalidate_placements(self) -> None:
        with self.lock:
            self._active.clear()
            self._uploaded.clear()

    def clear(self, output: Any, *, free: bool = False) -> None:
        with self.lock:
            had = bool(self._active) or (free and bool(self._uploaded))
            if self.protocol == "kitty" and had:
                try:
                    output.write_raw(KITTY_CLEAR_ALL if free else "\x1b_Ga=d,d=a,q=2\x1b\\")
                    output.flush()
                except Exception:  # noqa: BLE001
                    pass
            self._active.clear()
            if free:
                self._uploaded.clear()

    def sync(self, output: Any, log: Any) -> None:
        with self.lock:
            with log.lock:
                count = log._count()
                end = max(0, count - log.offset)
                target = self._target(log.lines[:end], log.top, log.height, bool(log.offset))
            if self.protocol == "kitty":
                need_upload = any(i not in self._uploaded for i in target)
                if target == self._active and not need_upload:
                    return
                buf: list[str] = []
                for img_id in list(self._active):
                    if img_id not in target:
                        buf.append(kitty_delete(img_id, free=False))
                placed: dict[int, Placement] = {}
                for img_id, rect in target.items():
                    if rect == self._active.get(img_id) and img_id in self._uploaded:
                        placed[img_id] = rect
                        continue
                    cached = self._kitty_cache.get(img_id)
                    if cached is None:
                        entry = self._entries.get(img_id)
                        if entry is None:
                            continue
                        cached = prepare_kitty_png(entry[1])
                        if cached is None:
                            continue
                        self._kitty_cache[img_id] = cached
                    png, px_w, px_h = cached
                    if img_id in self._active:
                        buf.append(kitty_delete(img_id, free=False))
                    if img_id not in self._uploaded:
                        buf.append(kitty_transmit(img_id, png))
                        self._uploaded.add(img_id)
                    screen_y, screen_x, cols, vis_rows, first_vis, last_vis, total_rows = rect
                    sy = round(px_h * first_vis / total_rows)
                    sy_end = round(px_h * (last_vis + 1) / total_rows)
                    sh = max(1, sy_end - sy)
                    buf.append(f"\x1b[{screen_y + 1};{screen_x + 1}H")
                    buf.append(kitty_place(img_id, src_x=0, src_y=sy, src_w=px_w, src_h=sh,
                                           cols=cols, rows=vis_rows))
                    placed[img_id] = rect
                if buf:
                    output.write_raw("\x1b7" + "".join(buf) + "\x1b8")
                    output.flush()
                self._active = placed
                return
            if self.protocol == "iterm":
                if target == self._active:
                    return
                buf = []
                placed = {}
                for img_id, rect in target.items():
                    payload = self._iterm_cache.get(img_id)
                    if payload is None:
                        entry = self._entries.get(img_id)
                        if entry is None:
                            continue
                        payload = prepare_iterm_bytes(entry[1])
                        self._iterm_cache[img_id] = payload
                    screen_y, screen_x, cols, _vis_rows, _f, _l, total_rows = rect
                    buf.append(f"\x1b[{screen_y + 1};{screen_x + 1}H")
                    buf.append(iterm_place(payload, cols, total_rows))
                    placed[img_id] = rect
                if buf:
                    output.write_raw("\x1b7" + "".join(buf) + "\x1b8")
                    output.flush()
                self._active = placed


class ViewedImages:
    """Rich renderable laying out one or more viewed images beneath the `◉ Viewed ...` line."""

    def __init__(self, items: list[tuple[str, bytes, tuple[int, int]]], *, protocol: str,
                 overlay: ImageOverlay | None = None, bg_hex: str = "#18181B",
                 gutter: str = " │  ", gutter_style: str = "rule", max_rows: int = MAX_ROWS) -> None:
        self.items = items
        self.protocol = protocol
        self.overlay = overlay
        self.bg_hex = bg_hex
        self.gutter = gutter
        self.gutter_style = gutter_style
        self.max_rows = max_rows

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        gutter_w = len(self.gutter)
        avail = max(options.max_width - gutter_w, 0)
        rows_layout = layout_items([d for _, _, d in self.items], avail,
                                   max_rows=self.max_rows, cell_aspect=cell_aspect_ratio())
        if not rows_layout:
            return
        gstyle = console.get_style(self.gutter_style)
        use_native = self.overlay is not None and self.protocol in ("kitty", "iterm")
        use_halfblocks = (self.protocol == "halfblock" or self.protocol == "iterm") and _pil_modules() is not None
        if not use_native and not use_halfblocks:
            return
        for row_items in rows_layout:
            row_h = max(r for _, _, _, r in row_items)
            rendered: list[tuple[int, int, int, int, int | None, list[list[Segment]] | None]] = []
            for idx, col_offset, cols, rows in row_items:
                digest, data, dims = self.items[idx]
                img_id = self.overlay.register(digest, data, dims) if use_native and self.overlay is not None else None
                hb = halfblock_rows(data, cols, rows, self.bg_hex) if use_halfblocks else None
                if img_id is None and hb is None:
                    continue
                rendered.append((col_offset, cols, rows, row_h, img_id, hb))
            if not rendered:
                continue
            for r in range(row_h):
                if use_native:
                    for col_offset, cols, rows, _rh, img_id, _hb in rendered:
                        if img_id is not None and r < rows:
                            marker = f"{MARKER_PREFIX}{img_id}:{r}:{gutter_w + col_offset}:{cols}:{rows}\x07"
                            yield Segment(marker, control=((1,),))
                yield Segment(self.gutter, gstyle)
                cursor = 0
                for col_offset, cols, rows, _rh, _img_id, hb in rendered:
                    if col_offset > cursor:
                        yield Segment(" " * (col_offset - cursor))
                    if r < rows and hb is not None and r < len(hb):
                        yield from hb[r]
                    else:
                        yield Segment(" " * cols)
                    cursor = col_offset + cols
                yield Segment.line()


def build_block(session_dir: Path, viewed: list[dict[str, Any]], *, protocol: str,
                overlay: ImageOverlay | None = None, bg_hex: str = "#18181B",
                gutter: str = " │  ", gutter_style: str = "rule",
                max_rows: int = MAX_ROWS) -> ViewedImages | None:
    """Resolve valid viewed image blobs from *session_dir*/image-blobs and return a renderable, or None."""
    if protocol == "off" or not viewed:
        return None
    if protocol == "halfblock" and _pil_modules() is None:
        return None
    loaded: list[tuple[str, bytes, tuple[int, int]]] = []
    for entry in viewed:
        if not isinstance(entry, dict):
            continue
        digest = entry.get("blob")
        if not isinstance(digest, str):
            continue
        data = imagefiles.read_blob(session_dir, digest)
        if data is None:
            continue
        if overlay is not None and protocol in ("kitty", "iterm") and not overlay.can_display(data):
            continue
        dims = imagefiles.image_dims(data)
        if dims is None:
            w, h = entry.get("w"), entry.get("h")
            dims = (int(w), int(h)) if w and h else (0, 0)
        loaded.append((digest, data, dims))
    if not loaded:
        return None
    return ViewedImages(loaded, protocol=protocol, overlay=overlay, bg_hex=bg_hex,
                        gutter=gutter, gutter_style=gutter_style, max_rows=max_rows)
