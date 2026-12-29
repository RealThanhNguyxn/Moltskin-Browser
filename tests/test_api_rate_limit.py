"""Per-token API rate limit: fixed one-minute window, structured 429 and the off switch."""

from __future__ import annotations

from fastapi.testclient import TestClient
import pytest

from moltskin.services.core import db, main, security

pytestmark = pytest.mark.usefixtures("data_dir")


@pytest.fixture(autouse=True)
def _clean_buckets():
    with security._RATE_LIMIT_LOCK:
        security._RATE_LIMIT_BUCKETS.clear()
    yield
    with security._RATE_LIMIT_LOCK:
        security._RATE_LIMIT_BUCKETS.clear()


def test_api_rate_limit_blocks_over_limit_and_off_switch_restores():
    db.init_db()
    db.set_setting("api_rate_limit_per_minute", 3)
    with TestClient(main.app) as client:
        headers = {"Host": "127.0.0.1:8765", "Authorization": f"Bearer {security.get_token()}"}
        for _ in range(3):
            assert client.get("/api/v1/profiles", headers=headers).status_code == 200
        blocked = client.get("/api/v1/profiles", headers=headers)
        assert blocked.status_code == 429
        assert blocked.json()["error"]["code"] == "RATE_LIMITED"
        assert blocked.headers.get("retry-after")

        db.set_setting("api_rate_limit_per_minute", 0)
        assert client.get("/api/v1/profiles", headers=headers).status_code == 200


def test_health_endpoint_is_exempt_from_rate_limit():
    db.init_db()
    db.set_setting("api_rate_limit_per_minute", 1)
    with TestClient(main.app) as client:
        for _ in range(5):
            assert client.get("/api/v1/health", headers={"Host": "127.0.0.1:8765"}).status_code == 200
