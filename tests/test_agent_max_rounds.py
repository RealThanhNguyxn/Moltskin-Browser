"""Tests for configurable Side Agent max_tool_rounds (API, executor loop, notice event, and UI wiring)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import pytest

from moltskin.services.core import agent as side_agent
from moltskin.services.core import db, main
from moltskin.services.core.agent_providers import (
    DEFAULT_MAX_TOOL_ROUNDS,
    MAX_MAX_TOOL_ROUNDS,
    MIN_MAX_TOOL_ROUNDS,
    normalize_max_tool_rounds,
)
from moltskin.services.core.security import get_token

ROOT = Path(__file__).resolve().parents[1]


def _parse_sse(chunks) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for raw in chunks:
        text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else str(raw)
        for block in text.split("\n\n"):
            line = block.strip()
            if line.startswith("data:"):
                events.append(json.loads(line[5:].strip()))
    return events


def _auth_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {get_token()}"}


def test_normalize_max_tool_rounds_bounds_and_strict_mode():
    assert DEFAULT_MAX_TOOL_ROUNDS == 20
    assert MIN_MAX_TOOL_ROUNDS == 5
    assert MAX_MAX_TOOL_ROUNDS == 100

    assert normalize_max_tool_rounds(None) == 20
    assert normalize_max_tool_rounds("40") == 40
    assert normalize_max_tool_rounds(1) == 5
    assert normalize_max_tool_rounds(999) == 100
    assert normalize_max_tool_rounds("bad") == 20

    assert normalize_max_tool_rounds(5, strict=True) == 5
    assert normalize_max_tool_rounds("60", strict=True) == 60
    assert normalize_max_tool_rounds(100, strict=True) == 100

    for bad in (None, "", "abc", 4, 101, 0, -5, True, False, 12.5, "12.5"):
        with pytest.raises(ValueError):
            normalize_max_tool_rounds(bad, strict=True)


def test_agent_config_api_persists_and_validates_max_tool_rounds(data_dir):
    db.init_db()

    with TestClient(main.app) as client:
        r0 = client.get("/api/v1/agent/config", headers=_auth_headers())
        assert r0.status_code == 200
        assert r0.json()["data"]["max_tool_rounds"] == 20

        r1 = client.put(
            "/api/v1/agent/config",
            headers=_auth_headers(),
            json={"max_tool_rounds": 40},
        )
        assert r1.status_code == 200
        assert r1.json()["data"]["max_tool_rounds"] == 40

        r2 = client.put(
            "/api/v1/agent/config",
            headers=_auth_headers(),
            json={"max_tool_rounds": "75"},
        )
        assert r2.status_code == 200
        assert r2.json()["data"]["max_tool_rounds"] == 75

        r_check = client.get("/api/v1/agent/config", headers=_auth_headers())
        assert r_check.status_code == 200
        assert r_check.json()["data"]["max_tool_rounds"] == 75

        for bad_val in (4, 101, "abc", True, 20.5):
            r_bad = client.put(
                "/api/v1/agent/config",
                headers=_auth_headers(),
                json={"max_tool_rounds": bad_val},
            )
            assert r_bad.status_code == 422, f"Expected 422 for {bad_val!r}, got {r_bad.status_code}"


def test_drive_loop_honors_configured_max_tool_rounds_and_emits_notice(data_dir, monkeypatch):
    db.init_db()
    side_agent.update_agent_config({"max_tool_rounds": 6})

    orch = side_agent.AgentOrchestrator()
    sess = orch.get_or_create_session()
    sess.messages.append({"role": "user", "content": "连续查询 10 次窗口状态"})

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
    monkeypatch.setattr(orch, "_persist_session", lambda *a, **kw: None)

    call_count = 0

    def _fake_tool(name, args, **kw):
        nonlocal call_count
        call_count += 1
        return {
            "summary": f"第 {call_count} 次查询完成",
            "result": {"step": call_count},
            "profiles": [],
            "card": None,
        }

    monkeypatch.setattr(side_agent, "execute_agent_tool", _fake_tool)

    round_i = 0

    def _always_tool_completion(messages, *, model, api_key, cancel_event=None):
        nonlocal round_i
        round_i += 1
        yield {
            "type": "_assistant_done",
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": f"call_{round_i}",
                        "type": "function",
                        "function": {"name": "list_profiles", "arguments": json.dumps({"seq": round_i})},
                    }
                ],
            },
        }

    with sess.turn_lock:
        events = _parse_sse(
            orch._drive_loop(
                sess,
                mode="auto",
                model="deepseek-chat",
                api_key="sk-test",
                completion_fn=_always_tool_completion,
            )
        )

    starts = [e for e in events if e.get("type") == "step_start"]
    assert len(starts) == 6
    assert [s["round"] for s in starts] == [1, 2, 3, 4, 5, 6]
    assert all(s["max_rounds"] == 6 for s in starts)

    texts = "".join(e.get("delta", "") for e in events if e.get("type") == "text")
    assert "6 轮" in texts

    notices = [e for e in events if e.get("type") == "notice" and e.get("code") == "MAX_ROUNDS_REACHED"]
    assert len(notices) == 1
    assert notices[0]["level"] == "warn"
    assert notices[0]["max_rounds"] == 6

    persisted_notices = [
        item for item in sess.ui_events
        if item.get("type") == "notice" and item.get("code") == "MAX_ROUNDS_REACHED"
    ]
    assert len(persisted_notices) == 1
    assert persisted_notices[0]["max_rounds"] == 6


def test_agent_chat_accepts_and_validates_per_turn_max_tool_rounds(data_dir, monkeypatch):
    db.init_db()
    side_agent.update_agent_config({"max_tool_rounds": 40})

    captured: dict[str, Any] = {}

    def _fake_stream_user_turn(self, **kwargs):
        captured.update(kwargs)
        yield 'data: {"type":"done","session_id":"s1","awaiting_confirm":false}\n\n'

    monkeypatch.setattr(side_agent.AgentOrchestrator, "stream_user_turn", _fake_stream_user_turn)

    with TestClient(main.app) as client:
        r_bad = client.post(
            "/api/v1/agent/chat",
            headers=_auth_headers(),
            json={"message": "hello", "max_tool_rounds": 101},
        )
        assert r_bad.status_code == 422
        assert r_bad.json()["error"]["code"] == "INVALID_MAX_TOOL_ROUNDS"

        r_ok = client.post(
            "/api/v1/agent/chat",
            headers=_auth_headers(),
            json={"message": "hello", "max_tool_rounds": 12},
        )
        assert r_ok.status_code == 200
        assert captured.get("max_tool_rounds") == 12


def test_frontend_max_tool_rounds_ui_contracts():
    dock_html = (ROOT / "web/partials/agent-dock.html").read_text("utf-8")
    settings_html = (ROOT / "web/partials/pages/settings.html").read_text("utf-8")
    state_js = (ROOT / "web/js/agent-state.js").read_text("utf-8")
    history_js = (ROOT / "web/js/agent-history.js").read_text("utf-8")
    settings_js = (ROOT / "web/js/settings.js").read_text("utf-8")
    agent_js = (ROOT / "web/js/agent.js").read_text("utf-8")

    assert 'id="agentRoundsBtn"' in dock_html
    assert 'data-cpop="maxRounds"' in dock_html
    assert 'id="sAgentRoundsChips"' in settings_html
    assert 'id="sAgentMaxRoundsInput"' in settings_html
    assert 'id="sAgentMaxRoundsApply"' in settings_html
    assert "MAX_ROUNDS_REACHED" in state_js
    assert "saveAgentMaxToolRounds" in state_js
    assert "openAgentRoundsPopover" in history_js
    assert "agentRoundsCustomInput" in history_js
    assert "#sAgentRoundsChips" in settings_js
    assert "max_tool_rounds: agentState.maxToolRounds" in agent_js
