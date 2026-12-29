"""The show_window broadcast action raises each target window without touching CDP."""

from __future__ import annotations

from moltskin.services.core import window_manager


def test_broadcast_show_window_raises_each_target(monkeypatch, tmp_path):
    raised: list = []

    def fake_raise(pdir) -> bool:
        raised.append(pdir)
        return True

    monkeypatch.setattr(window_manager, "bring_profile_to_front", fake_raise)
    results = window_manager.broadcast_action(
        [("pf_a", tmp_path / "a"), ("pf_b", tmp_path / "b")], action="show_window"
    )
    assert sorted(r["profile_id"] for r in results) == ["pf_a", "pf_b"]
    assert all(r["ok"] for r in results)
    assert {p for p in raised} == {tmp_path / "a", tmp_path / "b"}


def test_broadcast_show_window_reports_unraisable_windows(monkeypatch, tmp_path):
    monkeypatch.setattr(window_manager, "bring_profile_to_front", lambda pdir: False)
    results = window_manager.broadcast_action([("pf_a", tmp_path / "a")], action="show_window")
    assert results[0]["ok"] is False
    assert results[0]["error"]
