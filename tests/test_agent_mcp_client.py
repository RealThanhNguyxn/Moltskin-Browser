"""Hermetic tests for the Side Agent MCP client (v1) — no real MCP servers, no subprocesses."""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest

from moltskin.services.core import agent_mcp, db

pytestmark = pytest.mark.usefixtures("data_dir")


def _set_servers(entries):
    db.init_db()
    db.set_setting("agent_mcp_servers", entries)


# ---------------------------------------------------------------- normalize_servers


def test_normalize_stdio_entry():
    servers = agent_mcp.normalize_servers(
        [{"name": "docs", "type": "stdio", "command": "npx", "args": ["-y", "srv"], "env": {"K": "v"}}]
    )
    assert servers == [
        {
            "name": "docs",
            "type": "stdio",
            "command": "npx",
            "args": ["-y", "srv"],
            "env": {"K": "v"},
            "enabled": True,
        }
    ]


def test_normalize_http_entry_and_aliases():
    for alias in ("http", "streamable-http", "sse"):
        servers = agent_mcp.normalize_servers([{"name": "r1", "type": alias, "url": "https://host/mcp"}])
        assert len(servers) == 1
        assert servers[0]["type"] == "http"
        assert servers[0]["url"] == "https://host/mcp"


def test_normalize_rejects_bad_entries():
    bad = [
        {"type": "stdio", "command": "npx"},  # missing name
        {"name": "a b", "type": "stdio", "command": "npx"},  # space in name
        {"name": "../x", "type": "stdio", "command": "npx"},  # path traversal in name
        {"name": "s1", "type": "stdio"},  # stdio without command
        {"name": "s2", "type": "http"},  # http without url
        {"name": "s3", "type": "http", "url": "ftp://host/mcp"},  # non-http scheme
        "not-a-dict",  # non-dict entry
        {"name": "s4", "type": "websocket", "url": "wss://host"},  # unknown type
    ]
    assert agent_mcp.normalize_servers(bad) == []


def test_normalize_duplicate_names_and_cap():
    dup = [
        {"name": "s", "type": "http", "url": "https://a/mcp"},
        {"name": "s", "type": "http", "url": "https://b/mcp"},
    ]
    assert len(agent_mcp.normalize_servers(dup)) == 1
    many = [
        {"name": f"s{i}", "type": "http", "url": f"https://h{i}/mcp"}
        for i in range(agent_mcp._MAX_SERVERS + 5)
    ]
    assert len(agent_mcp.normalize_servers(many)) == agent_mcp._MAX_SERVERS


def test_normalize_json_string_input():
    servers = agent_mcp.normalize_servers('[{"name": "s", "type": "http", "url": "https://h/mcp"}]')
    assert len(servers) == 1 and servers[0]["name"] == "s"
    assert agent_mcp.normalize_servers("{not json") == []


# ---------------------------------------------------------------- configured_servers


def test_configured_servers_excludes_disabled():
    _set_servers(
        [
            {"name": "on", "type": "http", "url": "https://a/mcp"},
            {"name": "off", "type": "http", "url": "https://b/mcp", "enabled": False},
        ]
    )
    servers = agent_mcp.configured_servers()
    assert [s["name"] for s in servers] == ["on"]


# ---------------------------------------------------------------- tool naming roundtrip


def test_tool_name_roundtrip_with_double_underscore_in_tool():
    full = agent_mcp.mcp_tool_name("srv", "foo__bar")
    assert full == "mcp__srv__foo__bar"
    assert agent_mcp._split_tool_name(full) == ("srv", "foo__bar")
    assert agent_mcp._split_tool_name("mcp__onlyone") is None
    assert agent_mcp._split_tool_name("list_profiles") is None


# ---------------------------------------------------------------- mcp_tool_schemas


def _stub_tools(count=2):
    calls = {"n": 0}

    def stub(server):
        calls["n"] += 1
        return [
            {"name": f"tool{i}", "description": f"desc {i}", "inputSchema": {"type": "object", "properties": {}}}
            for i in range(count)
        ]

    return stub, calls


def test_schemas_cache_stale_while_error(monkeypatch):
    _set_servers([{"name": "srv", "type": "stdio", "command": "npx"}])
    stub, calls = _stub_tools()
    monkeypatch.setattr(agent_mcp, "list_server_tools", stub)
    agent_mcp._clear_schema_cache()

    tools = agent_mcp.mcp_tool_schemas()
    assert calls["n"] == 1
    assert len(tools) == 2
    assert {t["function"]["name"] for t in tools} == {"mcp__srv__tool0", "mcp__srv__tool1"}
    assert all("[MCP:srv]" in t["function"]["description"] for t in tools)
    assert all(t["function"]["parameters"].get("type") == "object" for t in tools)

    # TTL cache: second call must NOT re-discover.
    agent_mcp.mcp_tool_schemas()
    assert calls["n"] == 1

    # Age the cache entry past the TTL and make discovery fail → stale-while-error fallback.
    name, (_, cached) = next(iter(agent_mcp._SCHEMA_CACHE.items()))
    agent_mcp._SCHEMA_CACHE[name] = (time.monotonic() - agent_mcp._SCHEMA_TTL_S - 1, cached)

    def boom(server):
        calls["n"] += 1
        return []  # list_server_tools is fail-soft: refresh failures surface as empty results

    monkeypatch.setattr(agent_mcp, "list_server_tools", boom)
    stale = agent_mcp.mcp_tool_schemas()
    assert stale == tools  # same stale schemas served despite the failure

    # Clearing the cache forces a fresh discovery attempt.
    agent_mcp._clear_schema_cache()
    assert agent_mcp.mcp_tool_schemas() == []
    assert calls["n"] == 3


def test_schemas_bad_inputSchema_sanitized(monkeypatch):
    _set_servers([{"name": "srv", "type": "http", "url": "https://h/mcp"}])

    def stub(server):
        return [{"name": "t", "description": "", "inputSchema": "not-a-dict"}]

    monkeypatch.setattr(agent_mcp, "list_server_tools", stub)
    agent_mcp._clear_schema_cache()
    tools = agent_mcp.mcp_tool_schemas()
    assert tools[0]["function"]["parameters"] == {"type": "object", "properties": {}}


# ---------------------------------------------------------------- call_server_tool / handler


def test_call_server_tool_success(monkeypatch):
    _set_servers([{"name": "srv", "type": "http", "url": "https://h/mcp"}])

    def fake_run(server, factory, timeout=agent_mcp._CALL_TIMEOUT_S):
        result = SimpleNamespace(
            content=[SimpleNamespace(type="text", text="hello")],
            isError=False,
            structuredContent=None,
        )
        return result

    monkeypatch.setattr(agent_mcp, "_run_async", fake_run)
    out = agent_mcp.call_server_tool("srv", "echo", {"text": "hi"})
    assert out["ok"] is True
    assert out["message"] == "hello"


def test_call_server_tool_unconfigured(monkeypatch):
    _set_servers([])
    out = agent_mcp.call_server_tool("srv", "echo", {})
    assert out["ok"] is False
    assert out["error"] == "SERVER_NOT_CONFIGURED"
    assert "srv" in out["message"]


def test_call_server_tool_exception(monkeypatch):
    _set_servers([{"name": "srv", "type": "http", "url": "https://h/mcp"}])

    def boom(server, factory, timeout=agent_mcp._CALL_TIMEOUT_S):
        raise RuntimeError("connect refused")

    monkeypatch.setattr(agent_mcp, "_run_async", boom)
    out = agent_mcp.call_server_tool("srv", "echo", {})
    assert out["ok"] is False
    assert "MCP call failed" in out["message"]


def test_mcp_tool_handler_missing_and_present(monkeypatch):
    assert agent_mcp.mcp_tool_handler("no_prefix") is None
    _set_servers([{"name": "srv", "type": "http", "url": "https://h/mcp"}])
    seen = {}

    def fake_call(server_name, tool, arguments):
        seen.update(server=server_name, tool=tool, arguments=arguments)
        return {"ok": True, "message": "ok", "error": ""}

    monkeypatch.setattr(agent_mcp, "call_server_tool", fake_call)
    handler = agent_mcp.mcp_tool_handler("mcp__srv__echo")
    assert handler is not None
    out = handler({"text": "hi"})
    assert out["ok"] is True
    assert seen == {"server": "srv", "tool": "echo", "arguments": {"text": "hi"}}


# ---------------------------------------------------------------- execute_agent_tool integration


def test_execute_agent_tool_routes_to_mcp(monkeypatch):
    _set_servers([{"name": "srv", "type": "http", "url": "https://h/mcp"}])
    called = {}

    class _FakeSession:
        async def call_tool(self, name, arguments):
            called["tool"] = name
            called["arguments"] = arguments
            return SimpleNamespace(
                content=[SimpleNamespace(type="text", text="hi-back")],
                isError=False,
                structuredContent=None,
            )

    def fake_run(server, factory, timeout=agent_mcp._CALL_TIMEOUT_S):
        called["server"] = server["name"]
        return asyncio.run(factory(_FakeSession()))

    monkeypatch.setattr(agent_mcp, "_run_async", fake_run)
    from moltskin.services.core.agent_tools import execute_agent_tool

    out = execute_agent_tool("mcp__srv__echo", {"text": "hi"})
    assert called["server"] == "srv"
    assert called["tool"] == "echo"
    assert "result" in out and "summary" in out
    assert out["message"] == "hi-back"


# ---------------------------------------------------------------- get_active_agent_tools


def test_get_active_agent_tools_includes_mcp(monkeypatch):
    _set_servers([{"name": "srv", "type": "stdio", "command": "npx"}])
    monkeypatch.setattr(agent_mcp, "list_server_tools", lambda server: [{"name": "echo", "description": "d", "inputSchema": {}}])
    agent_mcp._clear_schema_cache()
    from moltskin.services.core.agent_tools_schema import get_active_agent_tools

    tools = get_active_agent_tools()
    names = {t["function"]["name"] for t in tools}
    assert "mcp__srv__echo" in names
    assert "list_profiles" in names
