"""API tests. Run:  pytest -q
Builds a fresh database in a temp folder (synthetic data if C-MAPSS is absent)."""
import importlib
import os

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="session")
def client(tmp_path_factory):
    os.environ["DB_PATH"] = str(tmp_path_factory.mktemp("db") / "fleet.db")
    os.environ.pop("LLM_API_KEY", None)
    os.environ.pop("LLM_BASE_URL", None)
    import app.config, app.db, app.llm, app.pipeline, app.main
    for m in (app.config, app.db, app.llm, app.pipeline, app.main):
        importlib.reload(m)
    with TestClient(app.main.app) as c:
        yield c


def test_health(client):
    assert client.get("/api/health").json()["status"] == "ok"


def test_kpis_add_up(client):
    k = client.get("/api/kpis").json()
    assert k["total_engines"] > 0
    assert k["healthy"] + k["warning"] + k["critical"] == k["total_engines"]
    assert sum(b["engines"] for b in k["rul_distribution"]) == k["total_engines"]


def test_engines_sorted_and_filtered(client):
    engines = client.get("/api/engines").json()
    ruls = [e["predicted_rul"] for e in engines]
    assert ruls == sorted(ruls)
    crit = client.get("/api/engines", params={"status": "critical"}).json()
    assert all(e["status"] == "critical" for e in crit)
    assert client.get("/api/engines", params={"status": "bad"}).status_code == 422


def test_engine_detail_and_report(client):
    unit = client.get("/api/engines").json()[0]["unit"]
    d = client.get(f"/api/engines/{unit}").json()
    assert d["readings"] and len(d["drifting_sensors"]) == 3
    r = client.get(f"/api/engines/{unit}/report").json()
    assert "Recommended action" in r["text"]
    assert client.get("/api/engines/99999").status_code == 404


def test_semantic_search_finds_relevant_logs(client):
    res = client.get("/api/search", params={"q": "compressor degradation", "k": 3}).json()
    assert 1 <= len(res["results"]) <= 3
    assert any("HPC" in h["text"] or "compressor" in h["text"].lower() for h in res["results"])


def test_ask_returns_grounded_answer(client):
    r = client.post("/api/ask", json={"question": "Which engines need removal?"}).json()
    assert r["sources"] and "[log" in r["text"]


def test_fleet_report(client):
    r = client.get("/api/report/fleet").json()
    assert "Headline" in r["text"]
    assert client.get("/api/report/fleet.md").text.startswith("# Fleet health report")
