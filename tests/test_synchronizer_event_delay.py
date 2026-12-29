"""The synchronizer accepts and clamps the inter-event replay delay (Roxy parity: enableClickDelay)."""

from __future__ import annotations

from moltskin.services.core import window_manager


def _start_with(sync: window_manager.SynchronizerManager, value) -> dict:
    return sync.start("pf_master", ["pf_follower"], lambda _pid: None, event_delay_ms=value)


def test_synchronizer_event_delay_plumbing_and_clamp():
    sync = window_manager.SynchronizerManager()
    try:
        assert _start_with(sync, 123)["event_delay_ms"] == 123
        assert _start_with(sync, 999999)["event_delay_ms"] == 5000
        assert _start_with(sync, -5)["event_delay_ms"] == 0
        assert _start_with(sync, None)["event_delay_ms"] == 0
    finally:
        sync.stop()
