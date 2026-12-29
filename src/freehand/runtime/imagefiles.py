"""Freeze local transcript images once and expand their session-relative references only for requests."""
from __future__ import annotations

import base64
import binascii
import hashlib
import re
import tempfile
import urllib.parse
from pathlib import Path
from typing import Any, Callable

try:
    from . import osutil
except ImportError:  # standalone runtime
    import osutil  # noqa: E402

PREFIX = "freehand-image:"
DIRECTORY = "image-blobs"
MAX_BYTES = 20_000_000


def image_mime(data: bytes) -> str:
    """Identify the format by its signature, not whether the file finished writing."""
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return ""


def image_dims(data: bytes) -> tuple[int, int] | None:
    """Return (width, height) from PNG, GIF, JPEG, or WEBP headers without decoding pixels."""
    if data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) >= 24:
        w, h = int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
        return (w, h) if w > 0 and h > 0 else None
    if data[:6] in (b"GIF87a", b"GIF89a") and len(data) >= 10:
        w, h = int.from_bytes(data[6:8], "little"), int.from_bytes(data[8:10], "little")
        return (w, h) if w > 0 and h > 0 else None
    if data[:3] == b"\xff\xd8\xff":
        i = 2
        while i < len(data):
            while i < len(data) and data[i] != 0xFF:
                i += 1
            while i < len(data) and data[i] == 0xFF:
                i += 1
            if i >= len(data):
                break
            marker = data[i]
            i += 1
            if marker in (0xD9, 0xDA) or i + 2 > len(data):
                break
            length = int.from_bytes(data[i:i + 2], "big")
            if length < 2 or i + length > len(data):
                break
            if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC) and length >= 7:
                h = int.from_bytes(data[i + 3:i + 5], "big")
                w = int.from_bytes(data[i + 5:i + 7], "big")
                return (w, h) if w > 0 and h > 0 else None
            i += length
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP" and len(data) >= 25:
        chunk = data[12:16]
        if chunk == b"VP8X" and len(data) >= 30:
            w = 1 + int.from_bytes(data[24:27], "little")
            h = 1 + int.from_bytes(data[27:30], "little")
            return (w, h) if w > 0 and h > 0 else None
        if chunk == b"VP8L" and data[20] == 0x2F:
            bits = int.from_bytes(data[21:25], "little")
            w, h = (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
            return (w, h) if w > 0 and h > 0 else None
        if chunk == b"VP8 " and len(data) >= 30 and data[23:26] == b"\x9d\x01\x2a":
            w = int.from_bytes(data[26:28], "little") & 0x3FFF
            h = int.from_bytes(data[28:30], "little") & 0x3FFF
            return (w, h) if w > 0 and h > 0 else None
    return None


def blob_path(home: Path, digest: str) -> Path | None:
    """Path to a content-addressed snapshot inside *home*/image-blobs, rejecting links and invalid names."""
    folder = home / DIRECTORY
    if not re.fullmatch("[0-9a-f]{64}", digest) or osutil.is_link(folder):
        return None
    target = folder / digest
    if osutil.is_link(target) or not target.is_file():
        return None
    return target


def read_blob(home: Path, digest: str, limit: int = MAX_BYTES) -> bytes | None:
    """Read and integrity-check a stored image blob, returning None if missing, corrupt, or non-image."""
    target = blob_path(home, digest)
    if target is None:
        return None
    try:
        data = _read(target, limit)
    except (OSError, ValueError):
        return None
    if hashlib.sha256(data).hexdigest() != digest or not image_mime(data):
        return None
    return data


def store_viewed(home: Path, payload: str, workdir: Path, limit: int = MAX_BYTES) -> tuple[str, bytes, str] | None:
    """Ensure a viewed image payload has a snapshot in *home*/image-blobs. Returns (digest, data, mime) or None."""
    if not isinstance(payload, str) or not payload:
        return None
    if payload.startswith(PREFIX):
        digest = payload[len(PREFIX):]
        data = read_blob(home, digest, limit)
        return (digest, data, image_mime(data)) if data is not None else None
    try:
        if payload.startswith("data:image/") and ";base64," in payload:
            raw = re.sub(r"\s+", "", payload.split(";base64,", 1)[1])
            data = base64.b64decode(raw, validate=True)
            if len(data) > limit or not _looks_complete(data):
                return None
        else:
            drive = osutil.WINDOWS and re.match(r"^[A-Za-z]:[/\\]", payload)
            if not drive and payload[:5].lower() != "file:" and re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", payload):
                return None
            data = local_data(payload, workdir, home, limit)
        ref = _store(home, data)
    except (OSError, ValueError, RuntimeError):
        return None
    return ref[len(PREFIX):], data, image_mime(data)


def _complete_png(data: bytes) -> bool:
    # Check chunk boundaries and checksums without decompressing untrusted pixel data.
    if data[8:16] != b"\x00\x00\x00\x0dIHDR":
        return False
    view = memoryview(data)
    pos = 8
    has_pixels = False
    while pos + 12 <= len(data):
        size = int.from_bytes(data[pos:pos + 4], "big")
        kind = data[pos + 4:pos + 8]
        end = pos + 8 + size
        if end + 4 > len(data) or binascii.crc32(view[pos + 4:end]) != int.from_bytes(data[end:end + 4], "big"):
            return False
        if kind == b"IDAT" and size:
            has_pixels = True
        if kind == b"IEND":
            return has_pixels and size == 0
        pos = end + 4
    return False


def _looks_complete(data: bytes) -> bool:
    # A screenshot can have a valid signature while still being written. Check framing, not pixel decoding.
    mime = image_mime(data)
    if mime == "image/png":
        return _complete_png(data)
    if mime == "image/jpeg":
        scan = data.find(b"\xff\xda")
        return scan >= 0 and data.find(b"\xff\xd9", scan + 8) >= 0
    if mime == "image/gif":
        frame = data.find(b"\x2c", 13)
        return frame >= 0 and data.find(b"\x00;", frame + 11) >= 0
    if mime == "image/webp":
        end = 8 + int.from_bytes(data[4:8], "little")
        return 20 < end <= len(data) and data[12:16] in (b"VP8 ", b"VP8L", b"VP8X")
    return False


def _read(path: Path, limit: int) -> bytes:
    if not path.is_file():
        raise ValueError("image does not exist or is not a regular file.")
    with path.open("rb") as f:
        data = f.read(limit + 1)
    if len(data) > limit:
        raise ValueError("image is too large.")
    if not _looks_complete(data):
        raise ValueError("not a supported PNG, JPEG, GIF or WEBP image.")
    return data


def _local_path(raw: str) -> str:
    if raw.lower().startswith("file:"):
        url = urllib.parse.urlsplit(raw)
        if url.netloc.lower() not in ("", "localhost") or not url.path.startswith("/"):
            raise ValueError("not a local file URL.")
        raw = urllib.parse.unquote(url.path, errors="strict")
        if osutil.WINDOWS and re.match(r"^/[A-Za-z]:/", raw):
            raw = raw[1:]
    if osutil.WINDOWS and raw.replace("\\", "/").startswith("//"):
        raise ValueError("not a local file path.")
    if "\x00" in raw:
        raise ValueError("local image path contains a NUL byte.")
    return raw


def local_data(raw: str, workdir: Path, home: Path | None = None, limit: int = MAX_BYTES) -> bytes:
    raw = _local_path(raw)
    path = (workdir / Path(raw).expanduser()).resolve()
    roots = [workdir, Path(tempfile.gettempdir())]
    if not osutil.WINDOWS:
        roots.append(Path("/tmp"))
    if home and not osutil.is_link(home / "images"):
        roots.append(home / "images")
    if not any(root.resolve() in path.parents for root in roots):
        raise ValueError("image is outside the working, attachment and temporary directories.")
    return _read(path, limit)


def _store(home: Path, data: bytes) -> str:
    folder = home / DIRECTORY
    folder.mkdir(mode=0o700, exist_ok=True)
    if osutil.is_link(folder):
        raise ValueError("invalid image storage directory.")
    digest = hashlib.sha256(data).hexdigest()
    target = folder / digest
    if not target.exists():
        # Publish a complete snapshot even if a different process opens the conversation during the write.
        file = tempfile.NamedTemporaryFile(dir=folder, delete=False)
        try:
            with file:
                file.write(data)
            osutil.replace(file.name, target)
        finally:
            Path(file.name).unlink(missing_ok=True)
    return PREFIX + digest


def _url(block: dict[str, Any]) -> str | None:
    kind = block.get("type")
    if kind == "image":
        source = block.get("source") or {}
        if isinstance(source, dict):
            if source.get("type") == "base64" and source.get("data"):
                return None
            if source.get("type") == "url" and source.get("url"):
                return source["url"]
        return block.get("path")
    if kind in ("image_url", "input_image"):
        raw = block.get("image_url")
        while isinstance(raw, dict):
            raw = raw.get("url") or raw.get("image_url")
        return raw or block.get("path")
    fd = block.get("fileData")
    if isinstance(fd, dict) and isinstance(fd.get("fileUri"), str) and fd["fileUri"].startswith(PREFIX):
        return fd["fileUri"]
    return None


def _replace(items: list[dict[str, Any]], provider: str, convert: Callable[[str], str | None],
             inline: bool = False) -> list[dict[str, Any]]:
    def part(block: Any) -> Any:
        if not isinstance(block, dict):
            return block
        if block.get("type") == "tool_result" and isinstance(block.get("content"), list):
            return message(block)
        url = _url(block)
        if inline and block.get("type") == "image":
            source = block.get("source")
            if isinstance(source, dict) and source.get("type") == "base64":
                url = f"data:{source.get('media_type')};base64,{source.get('data')}"
        if inline and isinstance(block.get("inlineData"), dict):
            inl = block["inlineData"]
            if inl.get("mimeType") and inl.get("data"):
                url = f"data:{inl['mimeType']};base64,{inl['data']}"
        if not isinstance(url, str) or not url:
            return block
        cache = {"cache_control": block["cache_control"]} if "cache_control" in block else {}
        try:
            value = convert(url)
        except (OSError, ValueError, RuntimeError) as exc:
            reason = (exc.strerror or "could not read image") if isinstance(exc, OSError) else str(exc)
            if provider == "gemini":
                return {"text": "[harness] image not sent: " + reason}
            kind = "input_text" if provider == "openai-responses" else "text"
            return {"type": kind, "text": "[harness] image not sent: " + reason, **cache}
        if value is None:
            return block
        detail = block.get("detail")
        raw = block.get("image_url")
        if isinstance(raw, dict):
            detail = raw.get("detail", detail)
        options = {"detail": detail} if detail in ("auto", "low", "high") else {}
        if provider == "gemini":
            if value.startswith(PREFIX):
                return {"fileData": {"fileUri": value}}
            mime, data = value[5:].split(";base64,", 1)
            return {"inlineData": {"mimeType": mime, "data": data}}
        if provider == "anthropic":
            if value.startswith(PREFIX):
                source = {"type": "url", "url": value}
            else:
                mime, data = value[5:].split(";base64,", 1)
                source = {"type": "base64", "media_type": mime, "data": data}
            return {"type": "image", "source": source, **cache}
        if provider == "openai-responses":
            return {"type": "input_image", "image_url": value, **options}
        return {"type": "image_url", "image_url": {"url": value, **options}, **cache}

    def message(item: dict[str, Any], key: str = "content") -> dict[str, Any]:
        old = item[key]
        new = [part(b) for b in old]
        return item if all(a is b for a, b in zip(old, new)) else {**item, key: new}

    # Never interpret a path in free text, an assistant response, or a tool's arguments as an attachment.
    result = [
        message(m, "parts") if isinstance(m, dict) and m.get("role") == "user" and isinstance(m.get("parts"), list)
        else message(m) if isinstance(m, dict) and m.get("role") == "user" and isinstance(m.get("content"), list)
        else m for m in items
    ]
    return items if all(a is b for a, b in zip(items, result)) else result


def capture(agent: Any, pending: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    def freeze(url: str) -> str | None:
        if pending is not None and url.startswith("data:image/") and ";base64," in url:
            data = base64.b64decode(url.split(";base64,", 1)[1], validate=True)
            if len(data) > MAX_BYTES or not _looks_complete(data):
                raise ValueError("invalid or oversized image attachment.")
            return _store(agent.h, data)
        drive = osutil.WINDOWS and re.match(r"^[A-Za-z]:[/\\]", url)
        if not drive and url[:5].lower() != "file:" and re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", url):
            return None
        workdir = Path(agent.cfg.get("workdir") or "/app")
        cap = agent.cfg.get("image_max_bytes")
        limit = min(cap, MAX_BYTES) if type(cap) is int and cap > 0 else MAX_BYTES
        return _store(agent.h, local_data(url, workdir, agent.h, limit))

    if pending is not None:
        return _replace([pending], agent.provider.name, freeze, inline=True)
    return _replace(agent.items, agent.provider.name, freeze)


def outgoing(agent: Any, provider: str) -> list[dict[str, Any]]:
    encoded: dict[str, str] = {}

    def expand(url: str) -> str | None:
        if not url.startswith(PREFIX):
            return None
        if url in encoded:
            return encoded[url]
        digest = url[len(PREFIX):]
        folder = agent.h / DIRECTORY
        if (not re.fullmatch("[0-9a-f]{64}", digest) or osutil.is_link(folder)
                or osutil.is_link(folder / digest)):
            raise ValueError("invalid image snapshot.")
        data = _read(folder / digest, MAX_BYTES)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("image snapshot has changed.")
        encoded[url] = f"data:{image_mime(data)};base64,{base64.b64encode(data).decode('ascii')}"
        return encoded[url]

    return _replace(agent.items, provider, expand)
