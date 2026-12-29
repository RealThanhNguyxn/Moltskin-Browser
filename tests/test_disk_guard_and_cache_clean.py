"""Disk watermark launch guard, stopped-profile cache cleaning and the cache_clean schedule action."""

from __future__ import annotations

import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from moltskin.services.core import db, launcher, profile_helpers, scheduler

pytestmark = pytest.mark.usefixtures("data_dir")


def _insert_profile(pid: str, udir: Path, status: str = "stopped") -> None:
    with db.session() as conn:
        conn.execute(
            "INSERT INTO profiles(id,name,engine,user_data_dir,status,created_at,updated_at) "
            "VALUES (?,?, 'chromium', ?, ?, ?, ?)",
            (pid, pid, str(udir), status, db.now(), db.now()),
        )


def test_disk_guard_refuses_launch_below_watermark(tmp_path, monkeypatch):
    db.init_db()
    db.set_setting("min_free_disk_gb", 5)
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: SimpleNamespace(free=2 * 1024 ** 3))
    with pytest.raises(launcher.LaunchError) as exc_info:
        launcher._check_free_disk(tmp_path)
    assert exc_info.value.code == "LOW_DISK_SPACE"
    assert exc_info.value.status == 507


def test_disk_guard_off_by_default_and_passes_above_watermark(tmp_path, monkeypatch):
    db.init_db()
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: SimpleNamespace(free=2 * 1024 ** 3))
    launcher._check_free_disk(tmp_path)
    db.set_setting("min_free_disk_gb", 1)
    launcher._check_free_disk(tmp_path)


def test_cache_clean_removes_only_safe_dirs_and_skips_running(tmp_path):
    db.init_db()
    udir = tmp_path / "pf_cache"
    cache_dir = udir / "Default" / "Cache"
    cache_dir.mkdir(parents=True)
    (cache_dir / "entry").write_bytes(b"x" * 10)
    (udir / "Default" / "Cookies").write_bytes(b"keep")
    _insert_profile("pf_cache", udir, status="stopped")
    _insert_profile("pf_running", udir, status="running")

    stats = profile_helpers.clear_stopped_profiles_cache({"pf_cache", "pf_running"})
    assert stats["cleaned_profiles"] == 1
    assert stats["skipped_running"] == 1
    assert not cache_dir.exists()
    assert (udir / "Default" / "Cookies").read_bytes() == b"keep"

    stats_all = profile_helpers.clear_stopped_profiles_cache(None, skip_ids=frozenset({"pf_running"}))
    assert stats_all["cleaned_profiles"] == 1
    assert stats_all["skipped_running"] == 0


def test_cache_clean_schedule_action_wired_and_runs(tmp_path):
    db.init_db()
    assert "cache_clean" in scheduler.SCHEDULE_ACTIONS
    assert "cache_clean" in scheduler.valid_schedule_actions()
    assert scheduler.normalize_task_config({}, "cache_clean")["post_action"] == "keep"

    udir = tmp_path / "pf_sched"
    cache_dir = udir / "Default" / "Code Cache"
    cache_dir.mkdir(parents=True)
    (cache_dir / "e").write_bytes(b"y")
    _insert_profile("pf_sched", udir, status="stopped")

    result = scheduler._run_cache_clean_schedule(
        {"id": "sch_1", "target_type": "ids", "target_ids": ["pf_sched"]}
    )
    assert result["ok"] == 1
    assert result["failed"] == 0
    assert not cache_dir.exists()
