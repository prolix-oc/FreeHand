"""Read-only web documents on a separate loopback origin, never on the authenticated application origin."""
from __future__ import annotations

from collections.abc import Iterable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
from pathlib import Path
import secrets
import socket
import sys
import threading
from urllib.parse import quote, unquote, urlsplit


HTML_FILES = {".html", ".htm"}
TYPES = {".html": "text/html; charset=utf-8", ".htm": "text/html; charset=utf-8",
         ".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8",
         ".mjs": "text/javascript; charset=utf-8", ".json": "application/json",
         ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif",
         ".webp": "image/webp", ".svg": "image/svg+xml", ".ico": "image/x-icon", ".avif": "image/avif",
         ".woff": "font/woff", ".woff2": "font/woff2", ".ttf": "font/ttf", ".otf": "font/otf",
         ".mp4": "video/mp4", ".webm": "video/webm", ".mp3": "audio/mpeg", ".wav": "audio/wav"}
ASSET_MAX = 30_000_000


def normalize_host(raw: str) -> str:
    value = raw.strip()
    if value.startswith("[") and value.endswith("]"):
        value = value[1:-1]
    if not value or any(ch.isspace() or ch in "/\\@?#" for ch in value):
        raise ValueError(f"Invalid host {raw!r}.")
    try:
        ip = ipaddress.ip_address(value)
    except ValueError:
        if ":" in value:
            raise ValueError(f"Invalid host {raw!r} (omit the port).") from None
        return value.rstrip(".").lower()
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return str(ip.ipv4_mapped)
    return str(ip)


def format_host(host: str) -> str:
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return host
    return f"[{ip}]" if isinstance(ip, ipaddress.IPv6Address) else str(ip)


def is_wildcard_host(host: str) -> bool:
    return host in ("0.0.0.0", "::")


def is_loopback_host(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def local_socket_host(conn: socket.socket) -> str | None:
    try:
        addr = conn.getsockname()[0]
        ip = ipaddress.ip_address(addr)
    except (OSError, ValueError, IndexError):
        return None
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return str(ip.ipv4_mapped)
    return str(ip)


def parse_origin(raw: str) -> tuple[str, str, int]:
    parts = urlsplit(raw.strip())
    if (parts.scheme not in ("http", "https") or not parts.netloc or parts.path not in ("", "/")
            or parts.query or parts.fragment or parts.username is not None or parts.password is not None):
        raise ValueError(f"Invalid origin {raw!r} (expected http(s)://host[:port]).")
    try:
        raw_port = parts.port
    except ValueError:
        raise ValueError(f"Invalid origin {raw!r} (bad port).") from None
    host = normalize_host(parts.hostname or "")
    port = raw_port if raw_port is not None else (443 if parts.scheme == "https" else 80)
    if not 1 <= port <= 65535:
        raise ValueError(f"Invalid origin {raw!r} (bad port).")
    return parts.scheme, host, port


def format_origin(origin: tuple[str, str, int]) -> str:
    scheme, host, port = origin
    default_port = 443 if scheme == "https" else 80
    suffix = "" if port == default_port else f":{port}"
    return f"{scheme}://{format_host(host)}{suffix}"


def _parse_host_parts(header: str) -> tuple[str, int, bool] | None:
    value = header.strip()
    if not value or any(ch.isspace() or ch in "/\\@?#" for ch in value):
        return None
    explicit_port = False
    if value.startswith("["):
        end = value.find("]")
        if end < 0:
            return None
        raw_host, rest = value[1:end], value[end + 1:]
        if not rest:
            port = 80
        elif rest.startswith(":") and rest[1:].isascii() and rest[1:].isdigit():
            port, explicit_port = int(rest[1:]), True
        else:
            return None
        try:
            ip = ipaddress.ip_address(raw_host)
        except ValueError:
            return None
        if not isinstance(ip, ipaddress.IPv6Address):
            return None
        host = str(ip.ipv4_mapped) if ip.ipv4_mapped is not None else str(ip)
    elif ":" in value:
        raw_host, raw_port = value.rsplit(":", 1)
        if not raw_host or ":" in raw_host or not (raw_port.isascii() and raw_port.isdigit()):
            return None
        port, explicit_port = int(raw_port), True
        try:
            host = normalize_host(raw_host)
        except ValueError:
            return None
    else:
        port = 80
        try:
            host = normalize_host(value)
        except ValueError:
            return None
    if not 1 <= port <= 65535:
        return None
    return host, port, explicit_port


def parse_host_header(header: str) -> tuple[str, int] | None:
    parsed = _parse_host_parts(header)
    return None if parsed is None else (parsed[0], parsed[1])


def allowed_host(header: str, port: int, bind_host: str, allow_hosts: frozenset[str] = frozenset(),
                 conn: socket.socket | None = None,
                 allow_origins: frozenset[tuple[str, str, int]] = frozenset()) -> str | None:
    parsed = _parse_host_parts(header)
    if parsed is None:
        return None
    req_host, req_port, explicit_port = parsed
    if req_port != port:
        for _, origin_host, origin_port in allow_origins:
            if req_host == origin_host and (req_port == origin_port
                                            or (not explicit_port and origin_port in (80, 443))):
                return format_host(req_host)
        return None
    allowed = set(allow_hosts)
    if is_wildcard_host(bind_host):
        allowed.update(("localhost", "127.0.0.1"))
        if bind_host == "::":
            allowed.add("::1")
        # Wildcard binds accept the literal IP the packet arrived on, never an arbitrary DNS name.
        if conn is not None and (local := local_socket_host(conn)) is not None:
            allowed.add(local)
    else:
        allowed.add(bind_host)
        if is_loopback_host(bind_host):
            allowed.add("localhost")
    for _, origin_host, origin_port in allow_origins:
        if origin_port == port:
            allowed.add(origin_host)
    return format_host(req_host) if req_host in allowed else None


def preferred_lan_ip(bind_host: str) -> str:
    if not is_wildcard_host(bind_host):
        return bind_host
    targets = ((socket.AF_INET, "10.255.255.255"),)
    if bind_host == "::":
        targets = ((socket.AF_INET, "10.255.255.255"), (socket.AF_INET6, "2001:db8::1"))
    for family, target in targets:
        try:
            with socket.socket(family, socket.SOCK_DGRAM) as sock:
                sock.connect((target, 1))
                ip = ipaddress.ip_address(sock.getsockname()[0])
                if not ip.is_unspecified:
                    return str(ip.ipv4_mapped) if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped else str(ip)
        except (OSError, ValueError):
            continue
    return "::1" if bind_host == "::" else "127.0.0.1"


class _FreehandHTTPServer(ThreadingHTTPServer):
    # Waking PWAs burst static, API, and SSE sockets together; the stdlib default (5) drops connections.
    request_queue_size = 64

    def handle_error(self, request: object, client_address: object) -> None:
        # Mobile/PWA keep-alive and SSE clients routinely RST or drop sockets mid-read/write.
        if isinstance(sys.exc_info()[1], (BrokenPipeError, ConnectionResetError, ConnectionAbortedError,
                                           TimeoutError)):
            return
        super().handle_error(request, client_address)


class _IPv6ThreadingHTTPServer(_FreehandHTTPServer):
    address_family = socket.AF_INET6

    def __init__(self, server_address: tuple[str, int], handler: type[BaseHTTPRequestHandler],
                 *, dual_stack: bool = False) -> None:
        self._dual_stack = dual_stack
        super().__init__(server_address, handler)

    def server_bind(self) -> None:
        if self._dual_stack:
            try:
                self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
            except OSError:
                pass
        super().server_bind()


def make_http_server(host: str, port: int, handler: type[BaseHTTPRequestHandler]) -> ThreadingHTTPServer:
    normalized = normalize_host(host)
    try:
        ip = ipaddress.ip_address(normalized)
    except ValueError:
        try:
            family = socket.getaddrinfo(normalized, port, type=socket.SOCK_STREAM)[0][0]
        except OSError:
            family = socket.AF_INET
        if family == socket.AF_INET6:
            return _IPv6ThreadingHTTPServer((normalized, port), handler)
        return _FreehandHTTPServer((normalized, port), handler)
    if isinstance(ip, ipaddress.IPv6Address):
        return _IPv6ThreadingHTTPServer((normalized, port), handler, dual_stack=(normalized == "::"))
    return _FreehandHTTPServer((normalized, port), handler)


class HTMLPreviews:
    def __init__(self, host: str = "127.0.0.1", allow_hosts: Iterable[str] = ()) -> None:
        self.host = normalize_host(host)
        self.allow_hosts = frozenset(normalize_host(raw) for raw in allow_hosts)
        self.lock = threading.Lock()
        self.roots: dict[str, tuple[Path, str]] = {}
        self.httpd: ThreadingHTTPServer | None = None

    def url(self, path: Path, *, request_host: str | None = None) -> str:
        # Only the authenticated file endpoints mint a grant, after resolving the session's allowed roots.
        with self.lock:
            if self.httpd is None:
                handler = type("DocumentHandler", (PreviewHandler,), {"previews": self})
                self.httpd = make_http_server(self.host, 0, handler)
                self.httpd.daemon_threads = True
                threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": .1}, daemon=True).start()
            root = path.parent
            if request_host and not (is_loopback_host(self.host) and request_host == "localhost"):
                public_host = request_host
            else:
                public_host = format_host(preferred_lan_ip(self.host))
            port = self.httpd.server_port
            source = next((url for folder, url in self.roots.values()
                           if folder == root and url.startswith(f"http://{public_host}:{port}/")), None)
            if source is None:
                grant = secrets.token_urlsafe(24)
                if len(self.roots) >= 128:
                    self.roots.pop(next(iter(self.roots)))
                # Only a server-issued address may appear in the preview's security policy.
                source = f"http://{public_host}:{port}/{grant}/"
                self.roots[grant] = root, source
            return source + quote(path.name, safe="")

    def close(self) -> None:
        with self.lock:
            httpd, self.httpd = self.httpd, None
            self.roots.clear()
        if httpd is not None:
            httpd.shutdown()
            httpd.server_close()


class PreviewHandler(BaseHTTPRequestHandler):
    previews: HTMLPreviews

    def log_message(self, *args: object) -> None:
        pass

    def respond(self, status: int, body: bytes, kind: str = "text/plain; charset=utf-8",
                source: str = "'none'") -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        # The opaque sandbox can read its own static assets, including ES modules, but carries no app authority.
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Security-Policy", "sandbox allow-scripts; default-src 'none'; "
                         f"script-src 'unsafe-inline' {source}; style-src 'unsafe-inline' {source}; "
                         f"img-src data: blob: {source}; font-src data: {source}; media-src {source}; "
                         f"connect-src {source}; base-uri 'none'; form-action 'none'; object-src 'none'")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        matched_host = allowed_host(self.headers.get("Host", ""), self.server.server_port,
                                    self.previews.host, self.previews.allow_hosts, self.connection)
        if matched_host is None:
            self.respond(403, b"Not a local preview address.")
            return
        try:
            parts = unquote(urlsplit(self.path).path).split("/")
            grant = parts[1] if len(parts) > 2 else ""
            relative = parts[2:]
            with self.previews.lock:
                root, source = self.previews.roots.get(grant, (None, ""))
            # Hidden folders may hold credentials, not page assets. Recheck symlinks after files change on disk.
            if (root is None or not relative or any(not p or p.startswith(".") or "\\" in p
                                                    or any(ord(c) < 32 for c in p) for p in relative)):
                self.respond(404, b"Preview file not found.")
                return
            path = root.joinpath(*relative).resolve()
            if root not in path.parents or path.suffix.lower() not in TYPES or not path.is_file():
                self.respond(404, b"Preview file not found.")
                return
            with path.open("rb") as stream:
                if path.stat().st_size > ASSET_MAX:
                    self.respond(413, b"This preview asset is too large.")
                    return
                body = stream.read(ASSET_MAX + 1)
            if len(body) > ASSET_MAX:
                self.respond(413, b"This preview asset is too large.")
                return
            self.respond(200, body, TYPES[path.suffix.lower()], source)
        except (OSError, ValueError, RuntimeError):
            self.respond(404, b"Preview file not found.")
