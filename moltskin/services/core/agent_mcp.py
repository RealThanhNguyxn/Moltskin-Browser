"""Side Agent MCP client (v1): operator-configured external MCP servers become Side Agent tools.

Configuration lives under the settings key ``agent_mcp_servers`` (a JSON list). Each entry
describes one MCP server, in one of two shapes:

- stdio::

      {"name": "docs", "type": "stdio", "command": "npx", "args": ["-y", "..."], "env": {...}, "enabled": true}

- streamable HTTP::

      {"name": "remote", "type": "http", "url": "https://host/mcp", "enabled": true}

Each exposed tool is named ``mcp__<server>__<tool>`` so it can never collide with built-in
Side Agent tools, and it flows through the normal confirmation gates (unknown tools default
to the ``account`` gate).

v1 limitations (documented, deliberate):

- Every tool call opens a FRESH connection. stdio servers are re-spawned per call; there is
  no persistent server pool in this version.
- Tool discovery is cached for 60 seconds per server name, with stale-while-error fallback:
  if a refresh fails or returns nothing, the last known-good schema list keeps serving.
- Custom HTTP headers are NOT supported for streamable-HTTP servers. Authenticate via URL
  query parameters or (for stdio servers) environment variables.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Awaitable, Callable

from . import db

TOOL_PREFIX = "mcp__"

_SERVER_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$")
_SCHEMA_TTL_S = 60.0
_CALL_TIMEOUT_S = 120.0
_MAX_SERVERS = 16
_MAX_TOOLS = 100

# server name -> (monotonic timestamp, tool schemas)
_SCHEMA_CACHE: dict[str, tuple[float, list[dict[str, Any]]]] = {}


def normalize_servers(raw: Any) -> list[dict[str, Any]]:
    """Validate and normalize the ``agent_mcp_servers`` setting; invalid entries are skipped."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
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
        if not _SERVER_NAME_RE.match(name) or name in seen:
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
        elif stype in ("http", "streamable-http", "sse"):
            url = str(entry.get("url") or "").strip()
            if not url.startswith(("http://", "https://")):
                continue
            server["type"] = "http"
            server["url"] = url
        else:
            continue
        if entry.get("enabled") is False:
            server["enabled"] = False
        else:
            server["enabled"] = True
        seen.add(name)
        out.append(server)
    return out


def configured_servers() -> list[dict[str, Any]]:
    """Return enabled MCP servers from settings, normalized."""
    servers = normalize_servers(db.get_setting("agent_mcp_servers", []))
    return [s for s in servers if s.get("enabled", True)]


def mcp_tool_name(server_name: str, tool: str) -> str:
    """Build the fully-qualified Side Agent tool name for one MCP tool."""
    return f"{TOOL_PREFIX}{server_name}__{tool}"


def _split_tool_name(full: str) -> tuple[str, str] | None:
    """Split ``mcp__<server>__<tool>`` on the FIRST separator; tool names may contain '__'."""
    if not full.startswith(TOOL_PREFIX):
        return None
    rest = full[len(TOOL_PREFIX):]
    server, sep, tool = rest.partition("__")
    if not sep or not server or not tool:
        return None
    return server, tool


def _server_for_name(server_name: str) -> dict[str, Any] | None:
    for server in configured_servers():
        if server.get("name") == server_name:
            return server
    return None


@asynccontextmanager
async def _session_for(server: dict[str, Any]) -> AsyncIterator[Any]:
    """Open one MCP client session: spawn a stdio server or connect to a streamable-HTTP endpoint."""
    from mcp import StdioServerParameters
    from mcp.client.session import ClientSession
    from mcp.client.stdio import stdio_client
    from mcp.client.streamable_http import streamable_http_client

    if server.get("type") == "stdio":
        params = StdioServerParameters(
            command=str(server.get("command") or ""),
            args=[str(a) for a in (server.get("args") or [])],
            env=server.get("env") or None,
        )
        async with stdio_client(params) as streams:
            read, write = streams[0], streams[1]
            async with ClientSession(read, write, read_timeout_seconds=60.0) as session:
                await session.initialize()
                yield session
    else:
        async with streamable_http_client(str(server.get("url") or "")) as streams:
            read, write = streams[0], streams[1]
            async with ClientSession(read, write, read_timeout_seconds=60.0) as session:
                await session.initialize()
                yield session


def _run_async(
    server: dict[str, Any],
    factory: Callable[[Any], Awaitable[Any]],
    timeout: float = _CALL_TIMEOUT_S,
) -> Any:
    """Run one async MCP operation against a fresh session, with a hard timeout."""

    async def _runner() -> Any:
        async with _session_for(server) as session:
            return await factory(session)

    return asyncio.run(asyncio.wait_for(_runner(), timeout))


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

        return _run_async(server, _fetch)
    except Exception:
        return []


def _schemas_for(server: dict[str, Any]) -> list[dict[str, Any]]:
    """TTL-cached tool discovery per server name, with stale-while-error fallback."""
    name = str(server.get("name") or "")
    cached = _SCHEMA_CACHE.get(name)
    if cached and (time.monotonic() - cached[0]) < _SCHEMA_TTL_S:
        return cached[1]
    fresh = list_server_tools(server)
    if fresh:
        _SCHEMA_CACHE[name] = (time.monotonic(), fresh)
        return fresh
    if cached:
        return cached[1]
    return []


def _sanitize_schema(input_schema: Any) -> dict[str, Any]:
    if isinstance(input_schema, dict) and input_schema.get("type") == "object":
        return input_schema
    return {"type": "object", "properties": {}}


def mcp_tool_schemas() -> list[dict[str, Any]]:
    """Return OpenAI function-format tool schemas for every configured MCP server."""
    tools: list[dict[str, Any]] = []
    seen: set[str] = set()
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
                return tools
            seen.add(full_name)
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
    return tools


def call_server_tool(server_name: str, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Invoke one MCP tool on a freshly opened connection; never raises."""
    server = _server_for_name(server_name)
    if server is None:
        return {
            "ok": False,
            "message": f"MCP server '{server_name}' is not configured or disabled",
            "error": "SERVER_NOT_CONFIGURED",
        }
    try:

        async def _call(session: Any) -> Any:
            return await session.call_tool(tool, arguments or {})

        result = _run_async(server, _call)
        texts = [
            str(getattr(c, "text", ""))
            for c in (getattr(result, "content", None) or [])
            if getattr(c, "type", "") == "text"
        ]
        message = "\n".join(texts)[:8000]
        if not message:
            structured = getattr(result, "structuredContent", None)
            if structured is not None:
                try:
                    message = json.dumps(structured, ensure_ascii=False)[:8000]
                except (TypeError, ValueError):
                    message = ""
        if not message:
            message = tool
        is_error = bool(getattr(result, "isError", False))
        return {
            "ok": not is_error,
            "message": message,
            "error": "" if not is_error else "TOOL_ERROR",
        }
    except Exception as exc:
        return {
            "ok": False,
            "message": f"MCP call failed: {exc}"[:500],
            "error": str(exc)[:500],
        }


def mcp_tool_handler(full_name: str) -> Callable[[dict[str, Any]], dict[str, Any]] | None:
    """Return a sync handler for one ``mcp__<server>__<tool>`` tool, or None if malformed."""
    parts = _split_tool_name(full_name)
    if parts is None:
        return None
    server_name, tool = parts

    def handler(args: dict[str, Any]) -> dict[str, Any]:
        return call_server_tool(server_name, tool, args or {})

    return handler


def _clear_schema_cache() -> None:
    """Test helper: drop the per-server discovery cache."""
    _SCHEMA_CACHE.clear()
