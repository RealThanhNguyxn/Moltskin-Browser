"""Hermetic tests for the Side Agent MCP client (v1) — no real MCP servers, no subprocesses."""

from __future__ import annotations

import asyncio
import json
import re
import time
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest

from moltskin.services.core import agent as side_agent
from moltskin.services.core import agent_mcp, db, main, secret_store, security
from moltskin.services.core.agent_providers import AgentError

pytestmark = pytest.mark.usefixtures("data_dir")


def _set_servers(entries):
    db.init_db()
    db.set_setting("agent_mcp_servers", entries)
    agent_mcp.clear_schema_cache()


def _parse_sse(chunks) -> list[dict]:
    events = []
    for raw in chunks:
        text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else str(raw)
        for block in text.split("\n\n"):
            line = block.strip()
            if line.startswith("data:"):
                events.append(json.loads(line[5:].strip()))
    return events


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


def test_normalize_http_and_sse_entries():
    for alias in ("http", "streamable-http"):
        servers = agent_mcp.normalize_servers([{"name": "r1", "type": alias, "url": "https://host/mcp"}])
        assert len(servers) == 1
        assert servers[0]["type"] == "http"
        assert servers[0]["url"] == "https://host/mcp"

    sse_servers = agent_mcp.normalize_servers([{"name": "r2", "type": "sse", "url": "https://host/sse"}])
    assert len(sse_servers) == 1
    assert sse_servers[0]["type"] == "sse"
    assert sse_servers[0]["url"] == "https://host/sse"


def test_normalize_rejects_bad_entries_and_double_underscore_names():
    bad = [
        {"type": "stdio", "command": "npx"},  # missing name
        {"name": "a b", "type": "stdio", "command": "npx"},  # space in name
        {"name": "my__srv", "type": "http", "url": "https://host/mcp"},  # double underscore breaks split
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


# ---------------------------------------------------------------- tool naming roundtrip & 64-char limit


def test_tool_name_roundtrip_with_double_underscore_in_tool():
    full = agent_mcp.mcp_tool_name("srv", "foo__bar")
    assert full == "mcp__srv__foo__bar"
    assert agent_mcp._split_tool_name(full) == ("srv", "foo__bar")
    assert agent_mcp._split_tool_name("mcp__onlyone") is None
    assert agent_mcp._split_tool_name("list_profiles") is None


def test_long_and_special_char_tool_names_normalized_and_mapped(monkeypatch):
    _set_servers([{"name": "github_ops", "type": "http", "url": "https://h/mcp"}])
    raw_name = "repos.issues:create_very_long_remote_tool_name_exceeding_sixty_four_chars_total"
    monkeypatch.setattr(
        agent_mcp,
        "list_server_tools",
        lambda server: [{"name": raw_name, "description": "long", "inputSchema": {}}],
    )
    tools = agent_mcp.mcp_tool_schemas()
    assert len(tools) == 1
    exposed = tools[0]["function"]["name"]
    assert len(exposed) <= 64
    assert re.match(r"^[A-Za-z0-9_-]{1,64}$", exposed)
    assert agent_mcp.resolve_tool_target(exposed) == ("github_ops", raw_name)

    seen = {}

    def fake_call(server_name, tool, arguments):
        seen.update(server=server_name, tool=tool, arguments=arguments)
        return {"ok": True, "message": "ok", "error": "", "data": {"ok": True}, "result": {"ok": True}}

    monkeypatch.setattr(agent_mcp, "call_server_tool", fake_call)
    handler = agent_mcp.mcp_tool_handler(exposed)
    assert handler is not None
    handler({"a": 1})
    assert seen == {"server": "github_ops", "tool": raw_name, "arguments": {"a": 1}}


# ---------------------------------------------------------------- mcp_tool_schemas & timeouts


def _stub_tools(count=2):
    calls = {"n": 0}

    def stub(server):
        calls["n"] += 1
        return [
            {"name": f"tool{i}", "description": f"desc {i}", "inputSchema": {"type": "object", "properties": {}}}
            for i in range(count)
        ]

    return stub, calls


def test_schemas_cache_stale_while_error_and_config_fingerprint(monkeypatch):
    _set_servers([{"name": "srv", "type": "stdio", "command": "npx"}])
    stub, calls = _stub_tools()
    monkeypatch.setattr(agent_mcp, "list_server_tools", stub)

    tools = agent_mcp.mcp_tool_schemas()
    assert calls["n"] == 1
    assert len(tools) == 2
    assert {t["function"]["name"] for t in tools} == {"mcp__srv__tool0", "mcp__srv__tool1"}
    assert all("[MCP:srv]" in t["function"]["description"] for t in tools)
    assert all(t["function"]["parameters"].get("type") == "object" for t in tools)

    # TTL cache: second call must NOT re-discover.
    agent_mcp.mcp_tool_schemas()
    assert calls["n"] == 1

    # Age the cache entry past the TTL and make discovery fail -> stale-while-error fallback.
    cache_key, (_, cached) = next(iter(agent_mcp._SCHEMA_CACHE.items()))
    agent_mcp._SCHEMA_CACHE[cache_key] = (time.monotonic() - agent_mcp._SCHEMA_TTL_S - 1, cached)

    def boom(server):
        calls["n"] += 1
        return []

    monkeypatch.setattr(agent_mcp, "list_server_tools", boom)
    stale = agent_mcp.mcp_tool_schemas()
    assert stale == tools

    # Changing server config changes fingerprint -> triggers fresh discovery immediately.
    monkeypatch.setattr(agent_mcp, "list_server_tools", stub)
    db.set_setting("agent_mcp_servers", [{"name": "srv", "type": "stdio", "command": "uvx"}])
    refreshed = agent_mcp.mcp_tool_schemas()
    assert len(refreshed) == 2
    assert calls["n"] == 3

    # Clearing the cache forces a fresh discovery attempt.
    monkeypatch.setattr(agent_mcp, "list_server_tools", boom)
    agent_mcp._clear_schema_cache()
    assert agent_mcp.mcp_tool_schemas() == []
    assert calls["n"] == 4


def test_list_server_tools_uses_short_discovery_timeout(monkeypatch):
    seen_timeout = {}

    def fake_run(server, factory, timeout=agent_mcp._CALL_TIMEOUT_S):
        seen_timeout["val"] = timeout
        return []

    monkeypatch.setattr(agent_mcp, "_run_async", fake_run)
    agent_mcp.list_server_tools({"name": "srv", "type": "http", "url": "https://h/mcp"})
    assert seen_timeout["val"] == agent_mcp._DISCOVER_TIMEOUT_S
    assert seen_timeout["val"] < agent_mcp._CALL_TIMEOUT_S


def test_schemas_bad_inputSchema_sanitized(monkeypatch):
    _set_servers([{"name": "srv", "type": "http", "url": "https://h/mcp"}])

    def stub(server):
        return [{"name": "t", "description": "", "inputSchema": "not-a-dict"}]

    monkeypatch.setattr(agent_mcp, "list_server_tools", stub)
    tools = agent_mcp.mcp_tool_schemas()
    assert tools[0]["function"]["parameters"] == {"type": "object", "properties": {}}


# ---------------------------------------------------------------- call_server_tool / handler


def test_call_server_tool_success_returns_non_null_result(monkeypatch):
    _set_servers([{"name": "srv", "type": "http", "url": "https://h/mcp"}])

    def fake_run(server, factory, timeout=agent_mcp._CALL_TIMEOUT_S):
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text="hello")],
            isError=False,
            structuredContent={"k": 1},
        )

    monkeypatch.setattr(agent_mcp, "_run_async", fake_run)
    out = agent_mcp.call_server_tool("srv", "echo", {"text": "hi"})
    assert out["ok"] is True
    assert out["message"] == "hello"
    assert out["result"]["text"] == "hello"
    assert out["result"]["structured"] == {"k": 1}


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
        return {"ok": True, "message": "ok", "error": "", "result": {"text": "ok"}}

    monkeypatch.setattr(agent_mcp, "call_server_tool", fake_call)
    handler = agent_mcp.mcp_tool_handler("mcp__srv__echo")
    assert handler is not None
    out = handler({"text": "hi"})
    assert out["ok"] is True
    assert seen == {"server": "srv", "tool": "echo", "arguments": {"text": "hi"}}


# ---------------------------------------------------------------- execute_agent_tool & executor loop


def test_execute_agent_tool_routes_to_mcp_and_surfaces_errors(monkeypatch):
    _set_servers([{"name": "srv", "type": "http", "url": "https://h/mcp"}])
    called = {}

    class _FakeSession:
        async def call_tool(self, name, arguments):
            called["tool"] = name
            called["arguments"] = arguments
            if name == "boom":
                return SimpleNamespace(
                    content=[SimpleNamespace(type="text", text="remote failure")],
                    isError=True,
                    structuredContent=None,
                )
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
    assert out["result"] is not None
    assert out["result"]["text"] == "hi-back"
    assert out["summary"] == "hi-back"

    with pytest.raises(AgentError, match="remote failure"):
        execute_agent_tool("mcp__srv__boom", {})


def test_mcp_tools_gated_in_confirm_publish_and_return_real_payload_in_drive_loop(monkeypatch):
    _set_servers([{"name": "srv", "type": "http", "url": "https://h/mcp"}])
    from moltskin.services.core.agent_tools import _needs_confirmation, describe_tool_call

    assert _needs_confirmation("confirm_account", "mcp__srv__echo", {}, set()) == "account"
    assert _needs_confirmation("confirm_publish", "mcp__srv__echo", {}, set()) == "account"
    assert _needs_confirmation("auto", "mcp__srv__echo", {}, set()) is None

    title, _, _ = describe_tool_call("mcp__srv__echo", {"text": "hi"})
    assert "srv" in title and "echo" in title

    monkeypatch.setattr(
        side_agent,
        "resolve_model_target",
        lambda model, fallback_api_key="": {
            "provider": "deepseek",
            "provider_name": "DeepSeek",
            "model": "deepseek-chat",
            "api_key": "sk-test",
            "base_url": "http://127.0.0.1:9999/v1",
        },
    )

    def fake_run(server, factory, timeout=agent_mcp._CALL_TIMEOUT_S):
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text="real-mcp-answer")],
            isError=False,
            structuredContent=None,
        )

    monkeypatch.setattr(agent_mcp, "_run_async", fake_run)

    # 1. confirm_publish must pause for confirmation instead of running silently.
    orch = side_agent.AgentOrchestrator()
    monkeypatch.setattr(orch, "_persist_session", lambda *a, **kw: None)
    sess_gate = orch.get_or_create_session()
    sess_gate.messages.append({"role": "user", "content": "call mcp"})

    def _one_mcp_call(messages, *, model, api_key, cancel_event=None):
        yield {
            "type": "_assistant_done",
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_mcp_1",
                        "type": "function",
                        "function": {"name": "mcp__srv__echo", "arguments": '{"text":"hi"}'},
                    }
                ],
            },
        }

    with sess_gate.turn_lock:
        gate_events = _parse_sse(
            orch._drive_loop(
                sess_gate,
                mode="confirm_publish",
                model="deepseek-chat",
                api_key="sk-test",
                completion_fn=_one_mcp_call,
            )
        )
    confirms = [e for e in gate_events if e.get("type") == "confirm_required"]
    assert len(confirms) == 1
    assert confirms[0]["confirm_kind"] == "account"

    # 2. auto mode executes the MCP tool and passes real text (not "null") back to the LLM.
    sess_auto = orch.get_or_create_session()
    sess_auto.messages.append({"role": "user", "content": "call mcp auto"})
    round_i = 0

    def _auto_completion(messages, *, model, api_key, cancel_event=None):
        nonlocal round_i
        round_i += 1
        if round_i == 1:
            yield from _one_mcp_call(messages, model=model, api_key=api_key, cancel_event=cancel_event)
        else:
            tool_msgs = [m for m in messages if m.get("role") == "tool"]
            assert tool_msgs and "real-mcp-answer" in tool_msgs[-1]["content"]
            assert tool_msgs[-1]["content"] != "null"
            yield {"type": "text", "delta": "done"}
            yield {"type": "_assistant_done", "message": {"role": "assistant", "content": "done"}}

    with sess_auto.turn_lock:
        auto_events = _parse_sse(
            orch._drive_loop(
                sess_auto,
                mode="auto",
                model="deepseek-chat",
                api_key="sk-test",
                completion_fn=_auto_completion,
            )
        )
    dones = [e for e in auto_events if e.get("type") == "step_done"]
    assert len(dones) == 1 and dones[0]["ok"] is True


# ---------------------------------------------------------------- settings API encryption & cache invalidation


def test_settings_put_encrypts_mcp_servers_validates_and_clears_cache(monkeypatch):
    db.init_db()
    auth = {"Host": "127.0.0.1:8765", "Authorization": f"Bearer {security.get_token()}"}
    secret_val = "sk-mcp-super-secret-99999"

    with TestClient(main.app) as client:
        r_bad_type = client.put("/api/v1/settings", headers=auth, json={"agent_mcp_servers": {"not": "list"}})
        assert r_bad_type.status_code == 422
        assert r_bad_type.json()["error"]["code"] == "INVALID_AGENT_MCP_SERVERS"

        r_bad_entry = client.put(
            "/api/v1/settings",
            headers=auth,
            json={"agent_mcp_servers": [{"name": "bad__name", "type": "http", "url": "https://h/mcp"}]},
        )
        assert r_bad_entry.status_code == 422
        assert r_bad_entry.json()["error"]["code"] == "INVALID_AGENT_MCP_SERVERS"

        r_ok = client.put(
            "/api/v1/settings",
            headers=auth,
            json={
                "agent_mcp_servers": [
                    {
                        "name": "docs",
                        "type": "stdio",
                        "command": "npx",
                        "args": ["-y", "docs-mcp"],
                        "env": {"API_KEY": secret_val},
                    }
                ]
            },
        )
        assert r_ok.status_code == 200
        assert "agent_mcp_servers" not in r_ok.json()["data"]

        r_get = client.get("/api/v1/settings", headers=auth)
        assert r_get.status_code == 200
        assert "agent_mcp_servers" not in r_get.json()["data"]

    # Raw SQLite setting must be encrypted and must not contain the plaintext secret.
    raw_stored = db.get_setting("agent_mcp_servers")
    assert isinstance(raw_stored, str) and secret_store.is_encrypted(raw_stored)
    assert secret_val not in raw_stored

    # configured_servers() transparently decrypts and returns the normalized server.
    servers = agent_mcp.configured_servers()
    assert len(servers) == 1
    assert servers[0]["name"] == "docs"
    assert servers[0]["env"]["API_KEY"] == secret_val


# ---------------------------------------------------------------- get_active_agent_tools


def test_get_active_agent_tools_includes_mcp(monkeypatch):
    _set_servers([{"name": "srv", "type": "stdio", "command": "npx"}])
    monkeypatch.setattr(agent_mcp, "list_server_tools", lambda server: [{"name": "echo", "description": "d", "inputSchema": {}}])
    from moltskin.services.core.agent_tools_schema import get_active_agent_tools

    tools = get_active_agent_tools()
    names = {t["function"]["name"] for t in tools}
    assert "mcp__srv__echo" in names
    assert "list_profiles" in names
