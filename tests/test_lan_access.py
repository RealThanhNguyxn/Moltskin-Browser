"""Opt-in LAN access: private-IP Host/Origin relaxation while DNS-name hosts stay rejected."""

from __future__ import annotations

from fastapi.testclient import TestClient
import pytest

from moltskin.services.core import db, main, security

pytestmark = pytest.mark.usefixtures("data_dir")

LAN_HOST = "192.168.63.20:8765"
LAN_ORIGIN = "http://192.168.63.20:8765"


def _headers(host: str, origin: str = "") -> dict:
    headers = {"Host": host}
    if origin:
        headers["Origin"] = origin
    return headers


def test_lan_host_and_origin_blocked_by_default():
    db.init_db()
    with TestClient(main.app) as client:
        r = client.get("/", headers=_headers(LAN_HOST))
        assert r.status_code == 403
        assert r.json()["error"]["code"] == "HOST_NOT_ALLOWED"

        r = client.get("/api/v1/health", headers=_headers("127.0.0.1:8765", LAN_ORIGIN))
        assert r.status_code == 403
        assert r.json()["error"]["code"] == "ORIGIN_NOT_ALLOWED"


def test_lan_access_when_setting_on_and_dns_names_still_rejected():
    db.init_db()
    db.set_setting("api_allow_lan", True)
    with TestClient(main.app) as client:
        r = client.get("/", headers=_headers(LAN_HOST))
        assert r.status_code == 200
        # Token-injection gating for non-loopback clients is covered by
        # test_master_token_never_injected_for_lan_clients: TestClient always
        # presents as "testclient", which pytest deliberately treats as loopback.

        r = client.get("/api/v1/health", headers=_headers("127.0.0.1:8765", LAN_ORIGIN))
        assert r.status_code == 200

        auth = _headers(LAN_HOST, LAN_ORIGIN)
        auth["Authorization"] = f"Bearer {security.get_token()}"
        assert client.get("/api/v1/profiles", headers=auth).status_code == 200

        # DNS-rebinding protection is untouched by the LAN toggle
        assert client.get("/", headers=_headers("evil.example.com:8765")).status_code == 403
        assert client.get("/api/v1/health", headers=_headers("rebind.attacker.net:8765")).status_code == 403


def test_lan_setting_can_be_turned_back_off():
    db.init_db()
    db.set_setting("api_allow_lan", True)
    db.set_setting("api_allow_lan", False)
    with TestClient(main.app) as client:
        assert client.get("/", headers=_headers(LAN_HOST)).status_code == 403


def test_master_token_never_injected_for_lan_clients():
    """Production client-IP semantics of the panel token-injection gate."""
    from moltskin.services.core.profile_helpers import _is_loopback_client

    class _Req:
        def __init__(self, host: str):
            self.client = type("C", (), {"host": host})()

    assert _is_loopback_client(_Req("192.168.63.50")) is False
    assert _is_loopback_client(_Req("10.0.0.8")) is False
    assert _is_loopback_client(_Req("127.0.0.1")) is True
