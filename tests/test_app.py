"""End-to-end through the HTTP routes."""

import re

import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.main import TABS, app
from app.session import sweep
from tests.conftest import tiny_log


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def assert_tabs_work(client):
    for tab in TABS:
        r = client.get(f"/tab/{tab}")
        assert r.status_code == 200
        assert "compute this view" not in r.text, tab


def test_landing_lists_samples(client):
    r = client.get("/")
    assert "Try with sample data" in r.text and "Order-to-Cash" in r.text
    assert "Zero data retention" in r.text


def test_sample_dashboard_end_to_end(client):
    r = client.post("/sample/purchase_to_pay")
    assert r.status_code == 200 and 'role="tablist"' in r.text
    assert_tabs_work(client)
    assert "<svg" in client.get("/map", params={"mode": "performance", "pct": 50}).text
    case_id = re.search(r"/case\?case_id=([\w-]+)", client.get("/tab/conformance").text).group(1)
    assert "Breaks rule" in client.get("/case", params={"case_id": case_id}).text
    assert "Baseline vs scenario" in client.post("/simulate", data={"automate::Approve Payment": "on"}).text
    assert "attachment" in client.get("/report.html?download=1").headers["content-disposition"]


def test_upload_mapping_flow(client, tmp_path):
    path = tmp_path / "my log.csv"
    tiny_log(12).to_csv(path, index=False)
    with path.open("rb") as f:
        r = client.post("/upload", files={"file": ("my log.csv", f, "text/csv")})
    assert 'value="Order ID" selected' in r.text and "Preview" in r.text
    form = {"case_id": "Order ID", "activity": "Step", "timestamp": "", "resource": "User"}
    assert "find a timestamp column" in client.post("/mapping/check", data=form).text
    r = client.post("/mapping", data={**form, "timestamp": "When"})
    assert r.headers["HX-Redirect"] == "/dashboard"
    assert_tabs_work(client)  # tiny single-variant log: every tab degrades gracefully
    assert "Not enough data" in client.get("/tab/predictions").text


def test_upload_rejects_bad_files(client, tmp_path):
    r = client.post("/upload", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert ".csv or .xes" in r.text
    r = client.post("/upload", files={"file": ("x.csv", b"x", "text/csv")},
                    headers={"content-length": str(settings.max_upload_mb * 2**20 + 1)})
    assert r.status_code == 413


def test_expired_session(client):
    client.cookies.clear()
    assert "session has ended" in client.get("/tab/overview").text
    assert client.get("/dashboard", follow_redirects=False).status_code == 303


def test_sweep_deletes_orphan_folders():
    orphan = settings.temp_root / "not-a-live-session"
    orphan.mkdir(parents=True, exist_ok=True)
    sweep()
    assert not orphan.exists()
