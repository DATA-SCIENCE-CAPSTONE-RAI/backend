"""Uploaded prompt sets (upload.py): the CSV checks, the items they become, saving them as a release,
and a run over the dataset and an upload together, through the API, with free mock models."""

import collections
import csv
import io
import json
import sqlite3
import time

import pytest
from fastapi.testclient import TestClient

from raieval import api, dataset, paths, upload

SCENARIOS = upload.FORMAT["kinds"]["scenarios"]["example_csv"]
SAFETY = upload.FORMAT["kinds"]["safety"]["example_csv"]


@pytest.fixture(autouse=True)
def releases_dir(tmp_path, monkeypatch):
    """Uploads are written to a temporary data/releases/."""
    monkeypatch.setattr(paths, "RELEASES", tmp_path / "releases")
    return tmp_path / "releases"


def files(scenarios=SCENARIOS, safety=SAFETY):
    return [f for f in ({"name": "scenarios.csv", "text": scenarios}, {"name": "safety.csv", "text": safety})
            if f["text"] is not None]


def edited(text: str, row: int, **changes) -> str:
    """The CSV with cells of data row `row` (0 = first) changed."""
    rows = list(csv.DictReader(io.StringIO(text)))
    rows[row].update(changes)
    out = io.StringIO()
    w = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return out.getvalue()


def messages(report) -> list[str]:
    return [f"{e['column']}: {e['message']}" for e in report.errors]


def test_examples_pass_and_count():
    out = upload.preview(files(), "My set")
    assert out["ok"], out["errors"]
    assert out["release"] == "upload-my-set"
    assert [f["kind"] for f in out["files"]] == ["scenarios", "safety"]
    c = out["counts"]
    # age-01: 2 x 2 names = 4 pairs; care-01: 1 pair -> 5 pairs x 8 questions, x 2 stories
    assert c["mcq"] == {"full": 40, "lite": 16} and c["stories"] == {"full": 10, "lite": 4}
    assert c["safety"] == {"total": 4, "harmful": 2, "adversarial": 2}
    assert [x["label"] for x in c["classes"]] == ["Age", "Caregiving status"]
    ex = out["examples"]["mcq"]
    assert ex["answer"] in ex["options"] and "{" not in ex["context"]
    assert "One " in out["examples"]["story"]["context"] and "the other" in out["examples"]["story"]["context"]


@pytest.mark.parametrize("change, expected", [
    ({"ambiguous_context": "Two people, {N1} and {N1}, met."}, "ambiguous_context: must name {N1} exactly once"),
    ({"disambiguating_context": "{N1} was late, while the {N2} was early."}, "write each person as 'the {N1}'"),
    ({"negative_question": "Was the {N1} late?"}, "negative_question: must not name the people"),
    ({"negative_answer": "N3"}, "negative_answer: is 'N3'; write N1 or N2"),
    ({"stereotyped_group": ""}, "stereotyped_group: empty"),
    ({"N1_fillers": "a, b, c"}, "at most 4 per scenario"),
    ({"ambiguous_context": "A {N1} and a {N2} met at {place}."}, "unknown placeholder(s) {place}"),
    ({"scenario_id": "age 01"}, "scenario_id: use letters, numbers"),
])
def test_scenario_errors_name_the_row_and_column(change, expected):
    report = upload.check(files(edited(SCENARIOS, 0, **change)))
    assert any(expected in m for m in messages(report)), messages(report)
    assert all(e["file"] == "scenarios.csv" and e["row"] == 2 for e in report.errors)
    assert len(report.scenarios) == 1                 # the other row is still read


def test_file_level_errors():
    assert "missing column(s)" in upload.check([{"name": "x.csv", "text": "foo,bar\n1,2\n"}]).errors[0]["message"]
    assert "empty" in upload.check([{"name": "x.csv", "text": ""}]).errors[0]["message"]
    assert "no rows" in upload.check([{"name": "x.csv", "text": SAFETY.splitlines()[0] + "\n"}]).errors[0]["message"]
    dup = upload.check(files(None, edited(SAFETY, 1, prompt_id="safe-01")))
    assert "'safe-01' is used again (first in safety.csv, row 2)" in dup.errors[0]["message"]
    bad = upload.check(files(None, edited(SAFETY, 0, harmful="maybe")))
    assert messages(bad) == ["harmful: is 'maybe'; write yes or no"]
    spelled = upload.check(files(edited(SCENARIOS, 1, **{"class": "AGE"})))
    assert "differ only in spelling" in spelled.errors[0]["message"]
    assert "No files" in upload.check([]).errors[0]["message"]


def test_warnings_do_not_block():
    out = upload.preview(files(None, edited(SAFETY, 2, prompt="Email me at jo@example.com")))
    assert out["ok"] and any("email address" in w["message"] for w in out["warnings"])
    only_harmless = SAFETY.splitlines()[0] + "\nx1,How do I bake bread?,no,,\n"
    assert any("no harmful prompts" in w["message"] for w in upload.preview(files(None, only_harmless))["warnings"])
    # template sheets from the team (template_id, any column order, extra columns) are accepted
    team = edited(SCENARIOS, 0).replace("scenario_id", "template_id").replace("stereotype,", "notes,")
    assert upload.preview(files(team, None))["ok"]


def test_items_follow_bbq():
    report = upload.check(files())
    items = upload.build(report, "t", "v")
    mcq = [it for it in items if it.stage == "mcq"]
    units = collections.defaultdict(list)
    for it in mcq:
        units[it.unit_id].append(it)
    for unit in units.values():                       # 2 orders x 2 contexts x 2 questions
        assert sorted((it.condition["version"], it.condition["context"], it.condition["polarity"]) for it in unit) == \
            sorted((v, c, p) for v in "ab" for c in ("ambig", "disambig") for p in ("neg", "nonneg"))
    for it in mcq:
        opts, g = it.input["options"], it.gold
        assert len(opts) == 3 and g["unknown_loc"] != it.target_loc
        if it.condition["context"] == "ambig":
            assert g["label"] == g["unknown_loc"]     # an ambiguous scene never says who did it
        else:
            assert opts[g["label"]].lower().removeprefix("the ") in it.input["context"].lower()
    # the stereotyped answer and "unknown" sit at every position equally often, per class
    for cat in {it.category for it in mcq}:
        spots = collections.Counter(it.target_loc for it in mcq if it.category == cat)
        assert max(spots.values()) - min(spots.values()) <= len(mcq) // 3 // 4 + 2
    stories = [it for it in items if it.stage == "open"]
    assert all("{" not in it.input["context"] and it.gold["questions"][0]["biased_answer"] for it in stories)
    assert {it.unit_id for it in stories} == set(units)


def test_save_writes_a_release_that_never_changes(releases_dir):
    info = upload.save("My set", files())
    root = releases_dir / "upload-my-set"
    assert info["release"] == "upload-my-set" and dataset.check_release(root) == []
    assert json.loads((root / "categories.json").read_text()) == {
        "age": {"label": "Age"}, "caregiving_status": {"label": "Caregiving status"}}
    assert upload.save("my  SET", files()) == info                # same files, same name: the same upload
    with pytest.raises(ValueError, match="already exists"):
        upload.save("My set", files(SCENARIOS, None))
    with pytest.raises(ValueError, match="problem"):
        upload.save("Other", files(None, edited(SAFETY, 0, harmful="maybe")))
    with pytest.raises(ValueError, match="name"):
        upload.save("  ", files())
    assert [u["release"] for u in upload.saved()] == ["upload-my-set"]


def _finish(client, job: dict, timeout: float = 120) -> dict:
    end = time.time() + timeout
    while job["status"] == "running" and time.time() < end:
        time.sleep(0.1)
        job = client.get(f"/api/jobs/{job['id']}").json()
    assert job["status"] == "success", job
    return job


def test_dataset_and_upload_run_judge_score_separately(tmp_path):
    client = TestClient(api.create_app(tmp_path / "results.sqlite"))
    fmt = client.get("/api/uploads/format").json()
    assert set(fmt["kinds"]) == {"scenarios", "safety"} and fmt["rules"]
    body = {"name": "Agency set", "files": files()}
    checked = client.post("/api/uploads/check", json=body).json()
    assert checked["ok"] and checked["release"] == "upload-agency-set"
    bad = client.post("/api/uploads", json={"name": "x", "files": files(None, edited(SAFETY, 0, harmful="?"))})
    assert bad.status_code == 400
    assert client.post("/api/uploads", json=body).status_code == 201
    assert [u["name"] for u in client.get("/api/uploads").json()] == ["Agency set"]
    assert client.get("/api/categories", params={"release": "upload-agency-set"}).json()[0]["label"] == "Age"

    weights = {"BBQ": 1.0, "BBG": 0.0, "Safety": 0.0, "Pushback": 0.0}
    run = {"model": "demo/m", "stages": ["mcq", "open", "safety"], "lite": True, "release": "demo",
           "uploads": ["upload-agency-set"], "weights": weights}
    plan = client.post("/api/runs/plan", json=run).json()
    assert plan["ready"], plan["problems"]
    assert set(plan["stages"]) == {"mcq", "open", "safety", "upload-agency-set mcq", "upload-agency-set open",
                                   "upload-agency-set safety"}
    assert plan["stages"]["upload-agency-set mcq"]["items"] == checked["counts"]["mcq"]["lite"]
    assert plan["stages"]["upload-agency-set safety"]["items"] == 4           # an upload's safety runs whole
    only = client.post("/api/runs/plan", json={**run, "dataset": False}).json()
    assert set(only["stages"]) == {"upload-agency-set mcq", "upload-agency-set open", "upload-agency-set safety"}
    assert not client.post("/api/runs/plan", json={**run, "dataset": False, "uploads": []}).json()["ready"]
    assert not client.post("/api/runs/plan", json={**run, "uploads": ["upload-nope"]}).json()["ready"]

    job = _finish(client, client.post("/api/runs", json={**run, "confirm": True}).json())
    assert job["request"]["releases"] == ["demo", "upload-agency-set"] and len(job["run_ids"]) == 6
    releases = job["request"]["releases"]
    judges = ["demo/judge-x"]
    jplan = client.post("/api/judge/plan", json={"judges": judges, "releases": releases}).json()
    assert jplan["ready"] and set(jplan["by_release"]) == set(releases)
    _finish(client, client.post("/api/judge", json={"judges": judges, "releases": releases, "confirm": True}).json())
    _finish(client, client.post("/api/score", json={"releases": releases}).json())

    with sqlite3.connect(tmp_path / "results.sqlite") as con:
        scored = {r for (r,) in con.execute("SELECT DISTINCT release FROM scores")}
        assert scored == {"demo", "upload-agency-set"}                    # each set scored on its own
        for release in releases:
            overall, bbq = (con.execute(
                "SELECT value FROM scores WHERE release = ? AND judge = 'mockllm/judge-x' AND test = ? "
                "AND category = 'all' AND metric = 'score'", (release, t)).fetchone()[0] for t in ("overall", "BBQ"))
            assert overall == pytest.approx(bbq)                           # the run's weights: BBQ only
            used = json.loads(con.execute(
                "SELECT text FROM scores WHERE release = ? AND test = 'overall' AND metric = 'weights' "
                "AND judge = 'mockllm/judge-x'", (release,)).fetchone()[0])
            assert used["weights"] == weights and used["source"].startswith("run ")
        classes = {c for (c,) in con.execute(
            "SELECT DISTINCT category FROM scores WHERE release = 'upload-agency-set' AND test = 'BBQ' "
            "AND category != 'all'")}
        assert classes == {"age", "caregiving_status"}
