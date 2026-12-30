"""Side Agent MCP client (v1): operator-configured external MCP servers become Side Agent tools.

Configuration lives under the settings key ``agent_mcp_servers`` (a JSON list, encrypted at
rest via ``secret_store`` when saved through ``PUT /api/v1/settings``). Each entry describes
one MCP server in one of three shapes:

- stdio::

      {"name": "docs", "type": "stdio", "command": "npx", "args": ["-y", "..."], "env": {...}, "enabled": true}

- streamable HTTP::

      {"name": "remote", "type": "http", "url": "https://host/mcp", "enabled": true}

- legacy SSE::

      {"name": "legacy", "type": "sse", "url": "https://host/sse", "enabled": true}

Each exposed tool is named ``mcp__<server>__<tool>`` (normalized to ``^[A-Za-z0-9_-]{1,64}$``
for OpenAI/Anthropic/DeepSeek compatibility), so it can never collide with built-in Side Agent
tools, and every call passes through human confirmation gates outside explicit ``auto`` mode.

v1 limitations (documented, deliberate):

- Every tool call opens a FRESH connection. stdio servers are re-spawned per call; there is
  no persistent server pool in this version.
- Tool discovery uses a short timeout (10s) and is cached for 60 seconds per server config
  fingerprint, with stale-while-error fallback.
- Custom HTTP headers are NOT supported in v1. Authenticate via URL query parameters (HTTP/SSE)
  or environment variables (stdio).
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import hashlib
import json
import re
import threading
import time
from typing import Any, AsyncIterator, Awaitable, Callable

from . import db, secret_store

TOOL_PREFIX = "mcp__"

# Server names cannot contain `__` so `mcp__<server>__<tool>` splits unambiguously.
_SERVER_NAME_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]|_(?!_)){0,23}$")
_SAFE_TOOL_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_NON_SAFE_CHAR_RE = re.compile(r"[^A-Za-z0-9_-]+")
_MAX_EXPOSED_NAME_LEN = 64

_SCHEMA_TTL_S = 60.0
_DISCOVER_TIMEOUT_S = 10.0
_CALL_TIMEOUT_S = 120.0
_MAX_SERVERS = 16
_MAX_TOOLS = 100

_CACHE_LOCK = threading.RLock()
# (server name, config fingerprint) -> (monotonic timestamp, tool schemas)
_SCHEMA_CACHE: dict[tuple[str, str], tuple[float, list[dict[str, Any]]]] = {}
# exposed OpenAI tool name -> (server_name, raw_remote_tool_name)
_EXPOSED_TOOL_MAP: dict[str, tuple[str, str]] = {}


def _server_fingerprint(server: dict[str, Any]) -> str:
    raw = json.dumps(server, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def normalize_servers(raw: Any) -> list[dict[str, Any]]:
    """Validate and normalize the ``agent_mcp_servers`` setting; invalid entries are skipped."""
    if isinstance(raw, str):
        text = raw.strip()
        if secret_store.is_encrypted(text):
            try:
                text = secret_store.decrypt(text) or ""
            except Exception:  # noqa: BLE001
                return []
        try:
            raw = json.loads(text)
        except (json.JSONDecodeError, ValueError):
            return []
    if not isinstance(raw, list):
        return []
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for entry in raw:
        if len(out) >= _MAX_SERVERS:
            break
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name") or "").strip()
        if not name or "__" in name or not _SERVER_NAME_RE.match(name) or name in seen:
            continue
        stype = str(entry.get("type") or "").strip().lower()
        server: dict[str, Any] = {"name": name}
        if stype == "stdio":
            command = str(entry.get("command") or "").strip()
            if not command:
                continue
            args = entry.get("args") or []
            if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
                continue
            server["type"] = "stdio"
            server["command"] = command
            server["args"] = [str(a) for a in args][:32]
            env = entry.get("env")
            if env is not None:
                if not isinstance(env, dict) or not all(
                    isinstance(k, str) and isinstance(v, str) for k, v in env.items()
                ):
                    continue
                server["env"] = {str(k): str(v) for k, v in env.items()}
        elif stype in ("http", "streamable-http"):
            url = str(entry.get("url") or "").strip()
            if not url.startswith(("http://", "https://")):
                continue
            server["type"] = "http"
            server["url"] = url
        elif stype == "sse":
            url = str(entry.get("url") or "").strip()
            if not url.startswith(("http://", "https://")):
                continue
            server["type"] = "sse"
            server["url"] = url
        else:
            continue
        server["enabled"] = entry.get("enabled") is not False
        seen.add(name)
        out.append(server)
    return out


def validate_and_encrypt_servers(raw: Any) -> list[dict[str, Any]] | str:
    """Strictly validate ``agent_mcp_servers`` for ``PUT /settings`` and encrypt at rest."""
    parsed = raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except (json.JSONDecodeError, ValueError) as exc:
            raise ValueError("agent_mcp_servers 必须是有效的 JSON 数组") from exc
    if not isinstance(parsed, list):
        raise ValueError("agent_mcp_servers 必须是服务配置数组")
    normalized = normalize_servers(parsed)
    if len(parsed) > _MAX_SERVERS:
        raise ValueError(f"agent_mcp_servers 最多支持 {_MAX_SERVERS} 个服务")
    if len(normalized) != len(parsed):
        raise ValueError(
            "agent_mcp_servers 包含无效条目（服务名需为字母数字/单下划线/连字符且不含 '__'，type 仅支持 stdio / http / streamable-http / sse）"
        )
    if not normalized:
        return []
    encoded = json.dumps(normalized, ensure_ascii=False)
    return secret_store.encrypt(encoded) or []


def configured_servers() -> list[dict[str, Any]]:
    """Return enabled MCP servers from settings, normalized (transparently decrypting vault strings)."""
    servers = normalize_servers(db.get_setting("agent_mcp_servers", []))
    return [s for s in servers if s.get("enabled", True)]


def mcp_tool_name(server_name: str, tool: str) -> str:
    """Build an OpenAI/Anthropic-safe Side Agent tool name (<= 64 chars, ``[A-Za-z0-9_-]``)."""
    candidate = f"{TOOL_PREFIX}{server_name}__{tool}"
    if _SAFE_TOOL_NAME_RE.match(candidate):
        return candidate
    safe_tool = _NON_SAFE_CHAR_RE.sub("_", str(tool or "")).strip("_") or "tool"
    prefix = f"{TOOL_PREFIX}{server_name}__"
    suffix = "_" + hashlib.sha256(f"{server_name}\0{tool}".encode("utf-8")).hexdigest()[:6]
    max_body = max(1, _MAX_EXPOSED_NAME_LEN - len(prefix) - len(suffix))
    return f"{prefix}{safe_tool[:max_body]}{suffix}"


def _split_tool_name(full: str) -> tuple[str, str] | None:
    """Split ``mcp__<server>__<tool>`` on the FIRST separator; tool names may contain '__'."""
    if not full.startswith(TOOL_PREFIX):
        return None
    rest = full[len(TOOL_PREFIX):]
    server, sep, tool = rest.partition("__")
    if not sep or not server or not tool:
        return None
    return server, tool


def resolve_tool_target(full_name: str) -> tuple[str, str] | None:
    """Resolve an exposed ``mcp__*`` tool name back to ``(server_name, raw_remote_tool_name)``."""
    with _CACHE_LOCK:
        mapped = _EXPOSED_TOOL_MAP.get(full_name)
    if mapped is not None:
        return mapped
    return _split_tool_name(full_name)


def _server_for_name(server_name: str) -> dict[str, Any] | None:
    for server in configured_servers():
        if server.get("name") == server_name:
            return server
    return None


@asynccontextmanager
async def _session_for(server: dict[str, Any], *, read_timeout_seconds: float = _CALL_TIMEOUT_S) -> AsyncIterator[Any]:
    """Open one MCP client session: spawn a stdio server or connect over streamable HTTP / SSE."""
    from mcp import StdioServerParameters
    from mcp.client.session import ClientSession
    from mcp.client.sse import sse_client
    from mcp.client.stdio import stdio_client
    from mcp.client.streamable_http import streamable_http_client

    stype = server.get("type")
    if stype == "stdio":
        params = StdioServerParameters(
            command=str(server.get("command") or ""),
            args=[str(a) for a in (server.get("args") or [])],
            env=server.get("env") or None,
        )
        async with stdio_client(params) as streams:
            read, write = streams[0], streams[1]
            async with ClientSession(read, write, read_timeout_seconds=read_timeout_seconds) as session:
                await session.initialize()
                yield session
    elif stype == "sse":
        async with sse_client(
            str(server.get("url") or ""),
            timeout=min(read_timeout_seconds, 15.0),
            sse_read_timeout=read_timeout_seconds,
        ) as streams:
            read, write = streams[0], streams[1]
            async with ClientSession(read, write, read_timeout_seconds=read_timeout_seconds) as session:
                await session.initialize()
                yield session
    else:
        async with streamable_http_client(str(server.get("url") or "")) as streams:
            read, write = streams[0], streams[1]
            async with ClientSession(read, write, read_timeout_seconds=read_timeout_seconds) as session:
                await session.initialize()
                yield session


def _run_async(
    server: dict[str, Any],
    factory: Callable[[Any], Awaitable[Any]],
    timeout: float = _CALL_TIMEOUT_S,
) -> Any:
    """Run one async MCP operation against a fresh session, with a hard timeout."""

    async def _runner() -> Any:
        async with _session_for(server, read_timeout_seconds=timeout) as session:
            return await factory(session)

    def _exec() -> Any:
        return asyncio.run(asyncio.wait_for(_runner(), timeout))

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return _exec()
    # Already inside a running event loop (e.g., async route/test): run in an isolated worker thread.
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(_exec).result(timeout=timeout + 5.0)


def list_server_tools(server: dict[str, Any]) -> list[dict[str, Any]]:
    """Discover one server's tools. Any failure returns [] — discovery must never crash the agent loop."""
    try:

        async def _fetch(session: Any) -> list[dict[str, Any]]:
            result = await session.list_tools()
            tools = []
            for tool in (getattr(result, "tools", None) or []):
                schema = getattr(tool, "inputSchema", None) or {}
                tools.append(
                    {
                        "name": str(getattr(tool, "name", "") or ""),
                        "description": str(getattr(tool, "description", "") or ""),
                        "inputSchema": schema if isinstance(schema, dict) else {},
                    }
                )
            return tools

        return _run_async(server, _fetch, timeout=_DISCOVER_TIMEOUT_S)
    except Exception:
        return []


def _schemas_for(server: dict[str, Any]) -> list[dict[str, Any]]:
    """TTL-cached tool discovery per server config fingerprint, with stale-while-error fallback."""
    cache_key = (str(server.get("name") or ""), _server_fingerprint(server))
    with _CACHE_LOCK:
        cached = _SCHEMA_CACHE.get(cache_key)
        if cached and (time.monotonic() - cached[0]) < _SCHEMA_TTL_S:
            return cached[1]
    fresh = list_server_tools(server)
    with _CACHE_LOCK:
        if fresh:
            _SCHEMA_CACHE[cache_key] = (time.monotonic(), fresh)
            return fresh
        cached_now = _SCHEMA_CACHE.get(cache_key)
        if cached_now:
            return cached_now[1]
    return []


def _sanitize_schema(input_schema: Any) -> dict[str, Any]:
    if isinstance(input_schema, dict) and input_schema.get("type") == "object":
        return input_schema
    return {"type": "object", "properties": {}}


def mcp_tool_schemas() -> list[dict[str, Any]]:
    """Return OpenAI function-format tool schemas for every configured MCP server."""
    tools: list[dict[str, Any]] = []
    seen: set[str] = set()
    new_map: dict[str, tuple[str, str]] = {}
    for server in configured_servers():
        server_name = str(server.get("name") or "")
        for tool in _schemas_for(server):
            tool_name = str(tool.get("name") or "")
            if not tool_name:
                continue
            full_name = mcp_tool_name(server_name, tool_name)
            if full_name in seen:
                continue
            if len(tools) >= _MAX_TOOLS:
                break
            seen.add(full_name)
            new_map[full_name] = (server_name, tool_name)
            description = f"[MCP:{server_name}] {tool.get('description') or tool_name}"
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": full_name,
                        "description": description[:900],
                        "parameters": _sanitize_schema(tool.get("inputSchema")),
                    },
                }
            )
        if len(tools) >= _MAX_TOOLS:
            break
    with _CACHE_LOCK:
        _EXPOSED_TOOL_MAP.clear()
        _EXPOSED_TOOL_MAP.update(new_map)
    return tools


def call_server_tool(server_name: str, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Invoke one MCP tool on a freshly opened connection; never raises."""
    server = _server_for_name(server_name)
    if server is None:
        err_msg = f"MCP server '{server_name}' is not configured or disabled"
        return {
            "ok": False,
            "message": err_msg,
            "error": "SERVER_NOT_CONFIGURED",
            "data": {"server": server_name, "tool": tool, "error": err_msg},
            "result": {"server": server_name, "tool": tool, "error": err_msg},
            "summary": err_msg,
        }
    try:

        async def _call(session: Any) -> Any:
            return await session.call_tool(tool, arguments or {})

        result = _run_async(server, _call, timeout=_CALL_TIMEOUT_S)
        texts = [
            str(getattr(c, "text", ""))
            for c in (getattr(result, "content", None) or [])
            if getattr(c, "type", "") == "text"
        ]
        message = "\n".join(texts)[:8000]
        structured = getattr(result, "structuredContent", None)
        if not message and structured is not None:
            try:
                message = json.dumps(structured, ensure_ascii=False)[:8000]
            except (TypeError, ValueError):
                message = ""
        if not message:
            message = tool
        is_error = bool(getattr(result, "isError", False))
        payload: dict[str, Any] = {
            "server": server_name,
            "tool": tool,
            "text": message,
        }
        if structured is not None:
            payload["structured"] = structured
        if is_error:
            payload["error"] = message
        return {
            "ok": not is_error,
            "message": message,
            "error": "" if not is_error else "TOOL_ERROR",
            "data": payload,
            "result": payload,
            "summary": message[:240],
        }
    except Exception as exc:
        err_msg = f"MCP call failed: {exc}"[:500]
        return {
            "ok": False,
            "message": err_msg,
            "error": str(exc)[:500],
            "data": {"server": server_name, "tool": tool, "error": err_msg},
            "result": {"server": server_name, "tool": tool, "error": err_msg},
            "summary": err_msg,
        }


def mcp_tool_handler(full_name: str) -> Callable[[dict[str, Any]], dict[str, Any]] | None:
    """Return a sync handler for one ``mcp__<server>__<tool>`` tool, or None if malformed."""
    parts = resolve_tool_target(full_name)
    if parts is None:
        return None
    server_name, tool = parts

    def handler(args: dict[str, Any]) -> dict[str, Any]:
        return call_server_tool(server_name, tool, args or {})

    return handler


def clear_schema_cache() -> None:
    """Drop the per-server discovery cache and exposed-name map."""
    with _CACHE_LOCK:
        _SCHEMA_CACHE.clear()
        _EXPOSED_TOOL_MAP.clear()


_clear_schema_cache = clear_schema_cache
