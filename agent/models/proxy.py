"""Connection-only HTTP proxy fallback for model and MCP clients."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
import ssl
from threading import Lock
from time import monotonic

import httpx
from httpx._utils import URLPattern, get_environment_proxies


_FIRST_CONNECT_TIMEOUT = 3.0
_MAX_PREFERENCES = 256
_preferences: OrderedDict[tuple[str, str, int, str], bool] = OrderedDict()
_preferences_lock = Lock()


class _Routes:
    def __init__(self, library, transport, *, pin_on_response=False, **options):
        self.library = library
        self.transport = transport
        self.options = options
        self.pools = {None: transport(**options)}
        self.pool_lock = Lock()
        # Use the same matching, precedence and NO_PROXY rules as HTTPX clients.
        self.patterns = sorted(
            (URLPattern(pattern), proxy) for pattern, proxy in get_environment_proxies().items()
        )
        self.pinned = {} if pin_on_response else None

    def choose(self, request):
        url = httpx.URL(str(request.url))
        proxy = next((proxy for pattern, proxy in self.patterns if pattern.matches(url)), None)
        if proxy is None or url.scheme not in ("http", "https"):
            return None, None, False
        origin = (url.scheme, url.host, url.port or (443 if url.scheme == "https" else 80))
        key = (*origin, proxy)
        if self.pinned is not None and key in self.pinned:
            return key, self.pinned[key], False
        with _preferences_lock:
            prefer_proxy = _preferences.get(key, False)
        return key, proxy if prefer_proxy else None, True

    def remember(self, key, proxy):
        if key is None:
            return
        if self.pinned is not None:
            self.pinned.setdefault(key, proxy)
        with _preferences_lock:
            _preferences[key] = proxy is not None
            _preferences.move_to_end(key)
            if len(_preferences) > _MAX_PREFERENCES:
                _preferences.popitem(last=False)

    def pool(self, proxy):
        with self.pool_lock:
            if proxy not in self.pools:
                try:
                    self.pools[proxy] = self.transport(proxy=proxy, **self.options)
                except (ValueError, ImportError):
                    raise self.library.ConnectError("Environment proxy configuration is invalid") from None
            return self.pools[proxy]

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
            # A short probe timeout can also mean a healthy route is slow.
            # Give it the remaining budget if the alternative cannot connect.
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
        for transport in self.routes.pools.values():
            transport.close()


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
            for transport in routes.pools.values():
                await transport.aclose()

    return AutoAsyncTransport()
