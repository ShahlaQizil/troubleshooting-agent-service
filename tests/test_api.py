"""End-to-end tests for the HTTP API using FastAPI's TestClient."""
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["kb_size"] > 0


def test_diagnose_returns_solution():
    resp = client.post("/diagnose", json={"query": "my wifi keeps disconnecting"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["escalate"] is False
    assert body["top_solution_id"]
    assert body["steps"]


def test_diagnose_escalates_on_unknown_problem():
    resp = client.post("/diagnose", json={"query": "zxqv unrelated nonsense tokens"})
    assert resp.status_code == 200
    assert resp.json()["escalate"] is True


def test_diagnose_rejects_empty_query():
    resp = client.post("/diagnose", json={"query": ""})
    assert resp.status_code == 422  # validation error


def test_metrics_endpoint():
    client.post("/diagnose", json={"query": "printer offline"})
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "no_match_rate" in resp.json()
