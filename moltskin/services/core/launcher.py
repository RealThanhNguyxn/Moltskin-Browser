"""Launcher：Moltskin Chromium 环境进程的启动、停止、状态回收（thin facade）。

Delegates implementation to ``moltskin.services.core._launcher`` modules while
preserving every public/private export, shared state container, and module
reference so existing callers and test monkeypatches work unchanged.
"""

from __future__ import annotations

import os
from pathlib import Path
import signal
import subprocess
import sys
from threading import Lock, Thread
import time

from moltskin._platforms import current as host_platform

from . import bookmarks_warmup, cdp, chromium, config, cookies as cookie_store, db, extensions, geoip, observation, profile_defaults, proxy_settings, social_accounts, translator
from ._launcher.autofill import (
    _auto_autofill_watcher,
    _clear_crash_exit_type,
    _resolve_profile_credentials,
)
from ._launcher.focus import (
    _activate_windows_panel,
    _macos_appkit_fns,
    _objc_appkit_fns,
    _objc_appkit_lock,
    activate_panel_window_fast,
    activate_pid_fast,
    capture_frontmost_pid,
    hide_pid_fast,
    hide_profile_window_fast,
    is_pid_hidden_fast,
    restore_frontmost_pid,
)
from ._launcher.lifecycle import (
    ACTIVE_STATES,
    SESSION_QUERY,
    LaunchError,
    _AUTO_BADGE_PALETTE,
    _PendingLaunch,
    _REAL_CLOSE_BROWSER,
    _REAL_EXPORT_LIVE_COOKIES,
    _active_bridges,
    _active_session,
    _chromium_directory,
    _close_bridge,
    _enabled_extension_ids,
    _finish_session,
    _headless_sessions,
    _monitor,
    _native_quit_sessions,
    _pid_alive,
    _proxy_hash,
    _recover_exit,
    _save_portable_snapshot,
    _session_alive,
    _truncate_visual_width,
    _window_watch_lock,
    _window_watch_state,
    derive_profile_badges,
    status,
    stop,
    stop_all_active,
    stop_profile,
)
from ._launcher.reconcile import (
    _reap_missing,
    _resume_session,
    check_closed_macos_windows,
    cleanup_browser_orphans,
    cleanup_orphans,
    macos_window_watch_interval,
    reap_stale,
)
from ._launcher.start import (
    _check_free_disk,
    _launch_impl,
    _launch_inputs,
    launch,
)
from .proxy_bridge import ProxyBridge, ProxyBridgeError
from .proxy_settings import chromium_proxy_server
from .secret_store import decrypt

__all__ = [
    "ACTIVE_STATES",
    "LaunchError",
    "Lock",
    "Path",
    "ProxyBridge",
    "ProxyBridgeError",
    "SESSION_QUERY",
    "Thread",
    "_AUTO_BADGE_PALETTE",
    "_PendingLaunch",
    "_REAL_CLOSE_BROWSER",
    "_REAL_EXPORT_LIVE_COOKIES",
    "_activate_windows_panel",
    "_active_bridges",
    "_active_session",
    "_auto_autofill_watcher",
    "_check_free_disk",
    "_chromium_directory",
    "_clear_crash_exit_type",
    "_close_bridge",
    "_enabled_extension_ids",
    "_finish_session",
    "_headless_sessions",
    "_launch_impl",
    "_launch_inputs",
    "_macos_appkit_fns",
    "_monitor",
    "_native_quit_sessions",
    "_objc_appkit_fns",
    "_objc_appkit_lock",
    "_pid_alive",
    "_proxy_hash",
    "_reap_missing",
    "_recover_exit",
    "_resolve_profile_credentials",
    "_resume_session",
    "_save_portable_snapshot",
    "_session_alive",
    "_truncate_visual_width",
    "_window_watch_lock",
    "_window_watch_state",
    "activate_panel_window_fast",
    "activate_pid_fast",
    "bookmarks_warmup",
    "capture_frontmost_pid",
    "cdp",
    "check_closed_macos_windows",
    "chromium",
    "chromium_proxy_server",
    "cleanup_browser_orphans",
    "cleanup_orphans",
    "config",
    "cookie_store",
    "db",
    "decrypt",
    "derive_profile_badges",
    "extensions",
    "geoip",
    "hide_pid_fast",
    "hide_profile_window_fast",
    "host_platform",
    "is_pid_hidden_fast",
    "launch",
    "macos_window_watch_interval",
    "observation",
    "os",
    "profile_defaults",
    "proxy_settings",
    "reap_stale",
    "restore_frontmost_pid",
    "signal",
    "social_accounts",
    "status",
    "stop",
    "stop_all_active",
    "stop_profile",
    "subprocess",
    "sys",
    "time",
    "translator",
]
