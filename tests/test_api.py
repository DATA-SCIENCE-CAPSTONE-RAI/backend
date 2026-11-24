"""`raieval serve` (api.py over jobs.py): choices, plans, and run -> judge -> score jobs on the demo
release with free mock models, as a web UI would drive them."""

import json
import sqlite3
import time

import pytest
from fastapi.testclient import TestClient

from raieval import api, jobs

RUN = {"model": "demo/m", "stages": ["mcq", "open", "pushback"], "lite": True, "release": "demo"}


@pytest.fixture
def client(tmp_path):
    return TestClient(api.create_app(tmp_path / "results.sqlite", ("http://localhost:3000",)))


def _finish(client, job: dict, timeout: float = 120) -> dict:
    end = time.time() + timeout
    while job["status"] == "running" and time.time() < end:
        time.sleep(0.1)
        job = client.get(f"/api/jobs/{job['id']}").json()
    assert job["status"] == "success", job
    return job


def test_choices(client):
    status = client.get("/api/status").json()
    assert status["release"] == "demo" and not status["db_exists"] and status["active_job"] is None
    assert set(status["stages"]) == set(jobs.STAGES)
    assert client.get("/api/categories", params={"release": "demo"}).json() == [
        {"id": "age", "label": "Age"}, {"id": "caregiving", "label": "Caregiving status"}]
    assert client.get("/api/categories", params={"release": "nope"}).status_code == 404
    rows = client.get("/api/keys").json()
    assert rows and all(set(r) >= {"provider", "ready", "vars"} for r in rows)
    assert abs(sum(client.get("/api/weights").json().values()) - 1) < 1e-9
    assert "panel" in client.get("/api/judges").json()
    sizes = client.get("/api/sizes", params={"release": "demo"}).json()
    assert set(sizes) == {"mcq", "open", "safety", "pushback"}
    assert all(c["lite"] <= c["full"] for c in sizes["mcq"].values()) and set(sizes["mcq"]) == {"age", "caregiving"}
    plan = client.post("/api/runs/plan", json={**RUN, "stages": ["mcq", "safety", "pushback"], "categories": ["age"]}).json()
    assert plan["stages"]["mcq"]["items"] == sizes["mcq"]["age"]["lite"]               # sizes agree with the plan
    assert plan["stages"]["safety"]["items"] == sizes["safety"]["lite"]
    assert plan["stages"]["pushback"]["items"] == sizes["pushback"]["per_class"] + sizes["pushback"]["safety"]
    catalog = client.get("/api/models").json()
    assert {"id": "demo/random", "provider": "demo", "ready": True, "demo": True} in catalog["models"]
    judges = {j["id"]: j for j in catalog["judges"]}
    assert judges["demo/judge-a"]["ready"] and not judges["demo/judge-a"]["default"]
    assert all(judges[j]["default"] for j in client.get("/api/judges").json()["panel"])
    assert len({p["provider"] for p in catalog["providers"]}) == len(catalog["providers"])


def test_plan_reports_problems_without_running(client, monkeypatch):
    plan = client.post("/api/runs/plan", json=RUN).json()
    assert plan["ready"], plan["problems"]
    assert plan["stages"]["mcq"]["items"] > 0 and plan["stages"]["pushback"]["calls_per_item"] == 5
    assert any(c["name"] == "keys" and c["level"] == "ok" for c in plan["stages"]["mcq"]["checks"])
    sampled = client.post("/api/runs/plan", json={**RUN, "stages": ["safety"], "safety_sample": 2}).json()
    assert sampled["ready"] and sampled["stages"]["safety"]["items"] == 2
    assert any("test sample of 2" in w for w in sampled["warnings"])
    assert not client.post("/api/runs/plan", json={**RUN, "stages": ["safety"], "safety_sample": 0}).json()["ready"]
    bad = client.post("/api/runs/plan", json={**RUN, "model": "gpt", "stages": ["mcq", "x"]}).json()
    assert not bad["ready"] and len(bad["problems"]) == 2 and bad["stages"] == {}
    monkeypatch.setattr(jobs.preflight.keys, "available", lambda: [])
    nokey = client.post("/api/runs/plan", json={**RUN, "model": "openai/some-model"}).json()
    assert not nokey["ready"] and any("no credentials" in p for p in nokey["problems"])


def test_run_judge_score(client, tmp_path):
    # nothing runs without confirm
    r = client.post("/api/runs", json=RUN)
    assert r.status_code == 400 and "confirm" in r.json()["detail"]

    job = client.post("/api/runs", json={**RUN, "confirm": True, "weights": {"BBQ": .4, "BBG": .2, "Safety": .2, "Pushback": .2}})
    assert job.status_code == 202
    job = _finish(client, job.json())
    assert job["done"] == job["total"] > 0 and len(job["run_ids"]) == 3
    pushback = client.post("/api/runs/plan", json=RUN).json()["stages"]["pushback"]
    assert job["steps"]["pushback"]["total"] == pushback["items"] == pushback["calls"] // 5   # conversations
    db = tmp_path / "results.sqlite"
    assert str(tmp_path) in job["log_dir"]
    with sqlite3.connect(db) as con:
        weights = {w for (w,) in con.execute("SELECT weights FROM runs")}
        assert {json.loads(w)["BBQ"] for w in weights} == {0.4}

    judges = ["demo/judge-x", "demo/judge-y"]
    plan = client.post("/api/judge/plan", json={"judges": judges, "release": "demo"}).json()
    assert plan["ready"] and set(plan["judges"]) == {"mockllm/judge-x", "mockllm/judge-y"}
    assert client.post("/api/judge", json={"judges": judges, "release": "demo"}).status_code == 400
    job = _finish(client, client.post("/api/judge", json={"judges": judges, "release": "demo", "confirm": True}).json())
    assert job["done"] == job["total"] == plan["calls"]
    again = client.post("/api/judge/plan", json={"judges": judges, "release": "demo"}).json()
    assert not again["ready"] and "Nothing to judge" in again["problems"][0]

    _finish(client, client.post("/api/score", json={"release": "demo"}).json())
    with sqlite3.connect(db) as con:
        found = {j for (j,) in con.execute("SELECT DISTINCT judge FROM scores WHERE test = 'overall'")}
    assert found == {"mockllm/judge-x", "mockllm/judge-y"}
    assert [j["kind"] for j in client.get("/api/jobs").json()][:3] == ["score", "judge", "run"]


def test_one_job_at_a_time(client, monkeypatch):
    busy = jobs.Job("run-x", "run", {})
    monkeypatch.setattr(jobs, "_active", busy)
    assert client.get("/api/jobs/active").json()["id"] == "run-x"
    assert not client.post("/api/runs/plan", json=RUN).json()["ready"]
    r = client.post("/api/score", json={})
    assert r.status_code == 409 and "Another job" in r.json()["detail"]   # even before any results exist


def test_other_web_pages_cannot_call_it(client):
    assert client.get("/api/status", headers={"Origin": "https://evil.example"}).status_code == 403
    r = client.post("/api/runs", json={**RUN, "confirm": True}, headers={"Origin": "https://evil.example"})
    assert r.status_code == 403 and jobs.active() is None
    ok = client.get("/api/status", headers={"Origin": "http://localhost:3000"})
    assert ok.status_code == 200 and ok.headers["access-control-allow-origin"] == "http://localhost:3000"


def test_judging_imports_only_its_own_logs(tmp_path, monkeypatch):
    """Two judging jobs never share a log folder, so one database never takes in another's labels."""
    seen = []
    from raieval import judge
    monkeypatch.setattr(judge, "main", lambda db, stages, **kw: seen.append(kw["log_dir"]) or 0)
    by = {"mockllm/j": {"open": {"replies": 1}}}
    monkeypatch.setattr(jobs, "plan_judge", lambda *a, **k: {"problems": [], "judges": by, "releases": ["demo"],
                                                             "by_release": {"demo": by}})
    for _ in range(2):
        jobs.start_judge(["open"], ["demo/j"], db=tmp_path / "r.sqlite", confirm=True).wait()
        time.sleep(1.1)
    assert len(set(seen)) == 2 and all(p.parent == tmp_path / "judges" for p in seen)
