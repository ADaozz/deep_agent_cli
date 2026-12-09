"""Global networking settings: parsing, real proxy routing, and process envs."""
from __future__ import annotations

import asyncio
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ssl
from threading import Thread

import httpx
import pytest

from agent.models.profile import ModelProfile
from agent.bootstrap.config import Settings
from agent.models.http import HTTP_ENV_VARS
from agent.models import proxy as routing
from agent.models.client import build_chat_model
from agent.mcp.adapter import build_transport
from agent.mcp.config import parse_server
from agent.execution.layout import sandbox_environment
from agent.tools.web import build_web_fetch_tool, build_web_search_tool


@pytest.mark.parametrize("value", [True, False])
def test_global_setting_and_process_environments(monkeypatch, tmp_path, value):
    for name in HTTP_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HTTPS_PROXY", "http://host-proxy:8080")
    monkeypatch.setenv("SSL_CERT_FILE", "/host/ca.pem")
    settings = Settings.from_mapping({"trust_env": value, "http_proxy_mode": "auto"}, workspace=tmp_path)
    assert settings.trust_env is value
    config = replace(settings.sandbox, env_set={"HTTP_PROXY": "http://explicit:8080"})
    env = sandbox_environment(config)
    transport = build_transport(parse_server("local", {
        "transport": "stdio", "command": "node", "args": ["server.js"],
        "env_passthrough": ["HTTPS_PROXY"],
    }), [], oauth_callback_timeout=1, trust_env=value, http_proxy_mode=settings.http_proxy_mode)
    for child_env in (env, transport.env or {}):
        assert (child_env.get("HTTPS_PROXY") == "http://host-proxy:8080") is value
        assert (child_env.get("SSL_CERT_FILE") == "/host/ca.pem") is value
        assert (child_env.get("NODE_USE_ENV_PROXY") == "1") is value
    assert (env.get("HTTP_PROXY") == "http://explicit:8080") is value


@pytest.mark.parametrize("value", ["true", 1, None, [], {}])
def test_global_setting_rejects_non_boolean(value):
    with pytest.raises(ValueError, match="trust_env must be a boolean"):
        Settings.from_mapping({"trust_env": value})


@pytest.mark.parametrize("value", [True, None, "proxy"])
def test_proxy_mode_requires_supported_value(value):
    with pytest.raises(ValueError, match="http_proxy_mode must be inherit or auto"):
        Settings.from_mapping({"http_proxy_mode": value})


@pytest.mark.parametrize(("trust_env", "mode", "use_proxy"), [
    (False, "inherit", False), (True, "inherit", True), (False, "auto", True),
])
def test_model_and_mcp_clients_route_via_environment_proxy(monkeypatch, trust_env, mode, use_proxy):
    for name in HTTP_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    endpoint = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setenv("HTTP_PROXY", endpoint)
    target = "http://127.0.0.1:1/check" if use_proxy else endpoint + "/check"
    model = build_chat_model(ModelProfile("test", "test"), trust_env=trust_env, http_proxy_mode=mode)
    transport = build_transport(parse_server("remote", {
        "transport": "streamable_http", "url": "http://example.invalid/mcp",
        "auth": {"type": "oauth"},
    }), [], oauth_callback_timeout=1, trust_env=trust_env, http_proxy_mode=mode)

    async def check_async():
        assert (await model.http_async_client.get(target)).text == "ok"
        async with transport.httpx_client_factory() as client:
            assert (await client.get(target)).text == "ok"
        # OAuth must use the same client policy as the MCP transport.
        async with transport.auth.httpx_client_factory() as client:
            assert (await client.get(target)).text == "ok"
        await model.http_async_client.aclose()

    try:
        assert model.http_client.get(target).text == "ok"
        asyncio.run(check_async())
        assert requests == [target if use_proxy else "/check"] * 4
    finally:
        model.http_client.close()
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize(("build_tool", "args", "payload"), [
    (build_web_search_tool, {"query": "test"}, {"results": []}),
    (build_web_fetch_tool, {"url": "https://example.com"}, {"title": "", "content": "Text"}),
])
def test_deepseek_web_tools_use_global_policy(monkeypatch, enabled, build_tool, args, payload):
    import httpx
    original = httpx.Client
    policies = []

    def client(**kwargs):
        policies.append(kwargs["trust_env"])
        return original(transport=httpx.MockTransport(lambda req: httpx.Response(
            200, json=payload, request=req,
        )), **kwargs)

    monkeypatch.setattr("agent.tools.web.httpx.Client", client)
    build_tool("test-key", trust_env=enabled).invoke(args)
    assert policies == [enabled]


@pytest.mark.parametrize("scheme", ["socks5", "socks5h"])
def test_socks_environment_allows_model_and_mcp_startup(monkeypatch, scheme):
    for name in HTTP_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ALL_PROXY", f"{scheme}://127.0.0.1:1080")
    model = build_chat_model(ModelProfile("test", "test"), trust_env=True)
    transport = build_transport(parse_server("remote", {
        "transport": "streamable_http", "url": "http://example.invalid/mcp",
    }), [], oauth_callback_timeout=1, trust_env=True)

    async def close_clients():
        async with transport.httpx_client_factory():
            pass
        await model.http_async_client.aclose()

    try:
        asyncio.run(close_clients())
    finally:
        model.http_client.close()


@pytest.mark.parametrize("enabled", [False, True])
def test_runner_preserves_policy_when_switching_models(monkeypatch, enabled):
    from deepagents.backends import StateBackend
    from langchain_core.messages import AIMessage
    from agent.runtime.runner import AgentRunner
    from tests.conftest import scripted_model

    settings = Settings(trust_env=enabled, http_proxy_mode="auto", llm_profiles=(
        ModelProfile("first", "first"), ModelProfile("second", "second"),
    ), llm_default="first")
    policies = []

    def build(profile, **kwargs):
        policies.append((kwargs["trust_env"], kwargs["http_proxy_mode"]))
        return scripted_model([AIMessage(content="ok")])

    monkeypatch.setattr("agent.runtime.runner.build_chat_model", build)
    runner = AgentRunner(settings=settings, backend=StateBackend())
    try:
        assert runner._spec.trust_env is enabled
        runner.request_model_change("second")
        assert runner.invoke("hello").status == "completed"
        assert policies == [(enabled, "auto"), (enabled, "auto")]
    finally:
        runner.close()


@pytest.fixture
def auto_proxy(monkeypatch):
    for name in HTTP_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ALL_PROXY", "http://127.0.0.1:1")
    monkeypatch.setattr(routing, "_preferences", routing.OrderedDict())


def test_auto_routes_are_reused_across_model_clients_per_origin(auto_proxy, monkeypatch):
    calls = []

    def pool(proxy=None, **_):
        def send(request):
            calls.append((request.url.host, proxy is not None))
            if request.url.host == "proxy-only.invalid" and proxy is None:
                assert request.extensions["timeout"]["connect"] == 3
                raise httpx.ConnectTimeout("direct route unavailable")
            return httpx.Response(200, content=b"ok")

        return httpx.MockTransport(send)

    monkeypatch.setattr(httpx, "HTTPTransport", pool)
    monkeypatch.setattr(httpx, "AsyncHTTPTransport", pool)
    for host in ("proxy-only.invalid", "direct.invalid", "proxy-only.invalid"):
        model = build_chat_model(ModelProfile("test", "test"), http_proxy_mode="auto")
        url = f"https://{host}/v1"
        with model.http_client.stream("POST", url) as response:
            assert b"".join(response.iter_bytes()) == b"ok"
        model.http_client.close()
        asyncio.run(model.http_async_client.aclose())

    async def receive():
        async with httpx.AsyncClient(transport=routing.auto_async_transport(httpx)) as client:
            async with client.stream("POST", "https://proxy-only.invalid/v1") as response:
                assert b"".join([chunk async for chunk in response.aiter_bytes()]) == b"ok"

    asyncio.run(receive())
    assert calls == [
        ("proxy-only.invalid", False), ("proxy-only.invalid", True),
        ("direct.invalid", False), ("proxy-only.invalid", True), ("proxy-only.invalid", True),
    ]


@pytest.mark.parametrize("failure", [
    "tls", "http", "send", "read", "both", "bypass", "no_proxy", "budget", "slow_direct",
])
def test_auto_route_switches_only_after_eligible_connect_errors(auto_proxy, monkeypatch, failure):
    calls = []

    class BrokenStream(httpx.SyncByteStream):
        def __iter__(self):
            raise httpx.ReadError("stream interrupted")

    def pool(proxy=None, **_):
        def send(request):
            calls.append((proxy is not None, request.extensions["timeout"]["connect"]))
            if failure == "tls":
                raise httpx.ConnectError("certificate") from ssl.SSLCertVerificationError()
            if failure == "http":
                return httpx.Response(503)
            if failure == "send":
                raise httpx.WriteError("partial write")
            if failure == "read":
                return httpx.Response(200, stream=BrokenStream())
            if failure == "both" or (failure == "slow_direct" and proxy is not None):
                raise httpx.ConnectError("unreachable")
            if failure == "slow_direct" and request.extensions["timeout"]["connect"] > 3:
                return httpx.Response(200)
            raise httpx.ConnectTimeout("unreachable")

        return httpx.MockTransport(send)

    monkeypatch.setattr(httpx, "HTTPTransport", pool)
    if failure == "bypass":
        monkeypatch.setenv("NO_PROXY", "example.invalid")
    if failure == "no_proxy":
        monkeypatch.delenv("ALL_PROXY")
    if failure == "budget":
        times = iter((0, 1))
        monkeypatch.setattr(routing, "monotonic", lambda: next(times))
    error = {
        "tls": httpx.ConnectError, "send": httpx.WriteError, "read": httpx.ReadError,
        "both": httpx.ConnectError,
    }.get(failure, httpx.ConnectTimeout)
    timeout = 1 if failure == "budget" else 10
    with httpx.Client(transport=routing.AutoHTTPTransport(), timeout=timeout) as client:
        if failure == "http":
            assert client.post("https://example.invalid").status_code == 503
        elif failure == "slow_direct":
            assert client.post("https://example.invalid").status_code == 200
        else:
            with pytest.raises(error):
                client.post("https://example.invalid")
    expected_routes = {"both": [False, True], "slow_direct": [False, True, False]}
    assert [used_proxy for used_proxy, _ in calls] == expected_routes.get(failure, [False])
    if failure in ("both", "slow_direct"):
        assert 0 < calls[1][1] < timeout
    elif failure in ("bypass", "no_proxy", "budget"):
        assert calls[0][1] == timeout


def test_auto_mcp_discovers_tools_with_unreachable_proxy(auto_proxy, tmp_path, http_mcp):
    from agent.mcp.manager import MCPManager

    manager = MCPManager(tmp_path / "mcp.json", http_proxy_mode="auto")
    try:
        result = manager.add_from_fields(name="local", transport="streamable_http", url=http_mcp.url)
        assert result.ok, result.message
        assert manager.get("local").tool_count > 0
    finally:
        manager.close()


def test_mcp_session_keeps_route_until_reopened(auto_proxy, monkeypatch):
    import httpx2

    calls = []
    proxy_reachable = True

    def pool(proxy=None, **_):
        def send(request):
            calls.append(proxy is not None)
            if (proxy is not None) != proxy_reachable:
                raise httpx2.ConnectTimeout("unreachable")
            return httpx2.Response(200)

        return httpx2.MockTransport(send)

    monkeypatch.setattr(httpx2, "AsyncHTTPTransport", pool)
    transport = build_transport(parse_server("remote", {
        "transport": "streamable_http", "url": "http://example.invalid/mcp",
    }), [], oauth_callback_timeout=1, http_proxy_mode="auto")

    async def run():
        nonlocal proxy_reachable
        async with transport.httpx_client_factory() as client:
            assert (await client.post(transport.url)).status_code == 200
            proxy_reachable = False
            with pytest.raises(httpx2.ConnectTimeout):
                await client.post(transport.url)
        async with transport.httpx_client_factory() as client:
            assert (await client.post(transport.url)).status_code == 200

    asyncio.run(run())
    assert calls == [False, True, True, True, False]
