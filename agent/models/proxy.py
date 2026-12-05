"""Connection-only HTTP proxy fallback for model and MCP clients (IPv6 & CIDR safe)."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
import ipaddress
import os
import ssl
from threading import Lock
from time import monotonic
from urllib.parse import urlsplit

import httpx

_FIRST_CONNECT_TIMEOUT = 3.0
_MAX_PREFERENCES = 256
_MAX_PINNED = 256
_MAX_POOLS = 32
_preferences: OrderedDict[tuple[str, str, int, str], bool] = OrderedDict()
_preferences_lock = Lock()


def _strip_brackets(host: str) -> str:
    h = host.strip().lower()
    if h.startswith("[") and h.endswith("]"):
        return h[1:-1]
    return h


def _parse_ip(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        return ipaddress.ip_address(_strip_brackets(host))
    except ValueError:
        return None


def _parse_no_proxy(raw: str) -> tuple[tuple[str, object], ...]:
    """Compile NO_PROXY entries into typed matchers supporting *, CIDR, IPv6, and domain suffixes."""
    rules: list[tuple[str, object]] = []
    for item in raw.split(","):
        token = item.strip()
        if not token:
            continue
        if token == "*":
            rules.append(("all", None))
            continue
        # Strip optional scheme (e.g. http://example.com)
        if "://" in token:
            token = urlsplit(token).netloc or token
        # Extract optional port while preserving IPv6 literals like [::1]:8080 or [::1] or ::1
        host_part = token
        port_part: int | None = None
        if host_part.startswith("["):
            close = host_part.find("]")
            if close != -1:
                rest = host_part[close + 1 :]
                host_part = host_part[1:close]
                if rest.startswith("/"):
                    try:
                        net = ipaddress.ip_network(host_part + rest, strict=False)
                        rules.append(("net", net))
                        continue
                    except ValueError:
                        pass
                elif rest.startswith(":") and rest[1:].isdigit():
                    port_part = int(rest[1:])
        elif "/" in host_part:
            # CIDR network (IPv4 or IPv6)
            try:
                net = ipaddress.ip_network(host_part, strict=False)
                rules.append(("net", net))
                continue
            except ValueError:
                pass
        elif host_part.count(":") == 1:
            h, p = host_part.rsplit(":", 1)
            if p.isdigit():
                host_part, port_part = h, int(p)
        ip = _parse_ip(host_part)
        if ip is not None:
            rules.append(("ip", (ip, port_part)))
            continue
        domain = host_part.lstrip(".").lower()
        if domain:
            rules.append(("domain", (domain, port_part)))
    return tuple(rules)


def _matches_no_proxy(host: str, port: int, rules: tuple[tuple[str, object], ...]) -> bool:
    if not rules:
        return False
    norm_host = _strip_brackets(host)
    ip = _parse_ip(norm_host)
    for kind, spec in rules:
        if kind == "all":
            return True
        if kind == "net" and ip is not None:
            net = spec
            if ip.version == net.version and ip in net:  # type: ignore[union-attr]
                return True
        elif kind == "ip" and ip is not None:
            target_ip, target_port = spec  # type: ignore[misc]
            if ip == target_ip and (target_port is None or target_port == port):
                return True
        elif kind == "domain":
            domain, target_port = spec  # type: ignore[misc]
            if (target_port is None or target_port == port) and (
                norm_host == domain or norm_host.endswith("." + domain)
            ):
                return True
    return False


def _env_proxy_map() -> tuple[dict[str, str], tuple[tuple[str, object], ...]]:
    env = os.environ
    proxies: dict[str, str] = {}
    for scheme, keys in (
        ("http", ("http_proxy", "HTTP_PROXY")),
        ("https", ("https_proxy", "HTTPS_PROXY")),
        ("all", ("all_proxy", "ALL_PROXY")),
    ):
        for key in keys:
            val = (env.get(key) or "").strip()
            if val:
                proxies[scheme] = val
                break
    no_proxy_raw = env.get("no_proxy") or env.get("NO_PROXY") or ""
    return proxies, _parse_no_proxy(no_proxy_raw)


class _Routes:
    def __init__(self, library, transport, *, pin_on_response=False, **options):
        self.library = library
        self.transport = transport
        self.options = options
        self.pools: OrderedDict[str | None, object] = OrderedDict([(None, transport(**options))])
        self.pool_lock = Lock()
        self.proxies, self.no_proxy_rules = _env_proxy_map()
        self.pinned: OrderedDict[tuple[str, str, int, str], str | None] | None = (
            OrderedDict() if pin_on_response else None
        )
        self.pinned_lock = Lock()

    def _proxy_for(self, scheme: str, host: str, port: int) -> str | None:
        if scheme not in ("http", "https") or not host:
            return None
        if _matches_no_proxy(host, port, self.no_proxy_rules):
            return None
        return self.proxies.get(scheme) or self.proxies.get("all")

    def choose(self, request):
        url = request.url
        scheme = str(url.scheme).lower()
        host = str(url.host or "")
        port = url.port or (443 if scheme == "https" else 80)
        proxy = self._proxy_for(scheme, host, port)
        if proxy is None:
            return None, None, False
        key = (scheme, host, port, proxy)
        if self.pinned is not None:
            with self.pinned_lock:
                if key in self.pinned:
                    return key, self.pinned[key], False
        with _preferences_lock:
            prefer_proxy = _preferences.get(key, False)
        return key, proxy if prefer_proxy else None, True

    def remember(self, key, proxy):
        if key is None:
            return
        if self.pinned is not None:
            with self.pinned_lock:
                if key not in self.pinned:
                    self.pinned[key] = proxy
                    if len(self.pinned) > _MAX_PINNED:
                        self.pinned.popitem(last=False)
        with _preferences_lock:
            _preferences[key] = proxy is not None
            _preferences.move_to_end(key)
            if len(_preferences) > _MAX_PREFERENCES:
                _preferences.popitem(last=False)

    def pool(self, proxy):
        with self.pool_lock:
            if proxy in self.pools:
                self.pools.move_to_end(proxy)
                return self.pools[proxy]
            try:
                created = self.transport(proxy=proxy, **self.options)
            except (ValueError, ImportError):
                raise self.library.ConnectError("Environment proxy configuration is invalid") from None
            self.pools[proxy] = created
            while len(self.pools) > _MAX_POOLS:
                # Never evict the direct (None) pool.
                evict_key = next((k for k in self.pools if k is not None), None)
                if evict_key is None:
                    break
                self.pools.pop(evict_key, None)
            return created

    def snapshot_pools(self) -> list[object]:
        with self.pool_lock:
            return list(self.pools.values())

    def can_retry(self, error):
        if not isinstance(error, (self.library.ConnectError, self.library.ConnectTimeout)):
            return False
        cause = error
        while cause is not None:
            if isinstance(cause, ssl.SSLError):
                return False
            cause = cause.__cause__
        return True


@contextmanager
def _connect_timeout(request, limit: float | None) -> Iterator[None]:
    original = request.extensions.get("timeout")
    timeouts = dict(original or {})
    timeouts["connect"] = limit
    request.extensions["timeout"] = timeouts
    try:
        yield
    finally:
        if original is None:
            request.extensions.pop("timeout", None)
        else:
            request.extensions["timeout"] = original


class _Attempts:
    def __init__(self, request, routes):
        self.request = request
        self.routes = routes
        self.key, self.first, self.can_switch = routes.choose(request)
        self.timeout = (request.extensions.get("timeout") or {}).get("connect")
        self.resume_first = False

    def __iter__(self):
        if not self.can_switch:
            yield self.first, None
            return
        timeout = self.timeout
        first_limit = min(timeout, _FIRST_CONNECT_TIMEOUT) if timeout is not None else _FIRST_CONNECT_TIMEOUT
        started = monotonic()
        yield self.first, first_limit
        remaining = None if timeout is None else timeout - (monotonic() - started)
        if remaining is None or remaining > 0:
            yield (self.key[-1] if self.first is None else None), remaining
        if self.resume_first:
            remaining = None if timeout is None else timeout - (monotonic() - started)
            if remaining is None or remaining > 0:
                yield self.first, remaining

    def can_continue(self, index, error):
        if not self.can_switch or not self.routes.can_retry(error):
            return False
        if index == 0:
            self.resume_first = (
                isinstance(error, self.routes.library.ConnectTimeout)
                and (self.timeout is None or self.timeout > _FIRST_CONNECT_TIMEOUT)
            )
            return True
        return index == 1 and self.resume_first

    @contextmanager
    def connect(self, proxy, timeout):
        if self.can_switch:
            with _connect_timeout(self.request, timeout):
                yield self.routes.pool(proxy)
        else:
            yield self.routes.pool(proxy)


class AutoHTTPTransport(httpx.BaseTransport):
    def __init__(self, **options):
        self.routes = _Routes(httpx, httpx.HTTPTransport, **options)

    def handle_request(self, request):
        attempts = _Attempts(request, self.routes)
        error = None
        for index, (proxy, timeout) in enumerate(attempts):
            try:
                with attempts.connect(proxy, timeout) as transport:
                    response = transport.handle_request(request)
            except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                if not attempts.can_continue(index, exc):
                    raise
                error = exc
                continue
            self.routes.remember(attempts.key, proxy)
            return response
        raise error

    def close(self):
        for transport in self.routes.snapshot_pools():
            transport.close()  # type: ignore[attr-defined]


def auto_async_transport(library, *, pin_on_response=False, **options):
    """Use the caller's HTTPX implementation and its native exception types."""
    routes = _Routes(library, library.AsyncHTTPTransport, pin_on_response=pin_on_response, **options)

    class AutoAsyncTransport(library.AsyncBaseTransport):
        async def handle_async_request(self, request):
            attempts = _Attempts(request, routes)
            error = None
            for index, (proxy, timeout) in enumerate(attempts):
                try:
                    with attempts.connect(proxy, timeout) as transport:
                        response = await transport.handle_async_request(request)
                except (library.ConnectError, library.ConnectTimeout) as exc:
                    if not attempts.can_continue(index, exc):
                        raise
                    error = exc
                    continue
                routes.remember(attempts.key, proxy)
                return response
            raise error

        async def aclose(self):
            for transport in routes.snapshot_pools():
                await transport.aclose()  # type: ignore[attr-defined]

    return AutoAsyncTransport()
