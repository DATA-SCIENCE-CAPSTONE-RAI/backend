"""Pre-run checks (`raieval check`) and the guarded run (`raieval run`), on the free mock model."""

import json
import sqlite3

import pytest

pytest.importorskip("inspect_ai")
from raieval import config, dataset, preflight  # noqa: E402

OPTS = dict(lite=True, categories="age")
N = 2 * 8                                     # demo: 2 age templates x 1 lite pair x 8 items


@pytest.fixture
def fast(monkeypatch):
    """Skip the manifest check (covered by test_dataset); keep the other checks real."""
    monkeypatch.setattr("raieval.dataset.check_release", lambda root: [])


def levels(checks):
    return {c.name: c.level for c in checks}


def test_ready_run_has_no_failures_and_a_plan():
    checks, plan = preflight.check("mcq", ["mockllm/model"], **OPTS)
    lv = levels(checks)
    assert lv["release"] == lv["prompt"] == lv["items"] == lv["keys"] == "ok"
    assert lv["pinned"] == "warn"                             # the demo has no pinned manifest
    assert plan.samples == N and plan.calls == N
    assert plan.max_output_tokens == N * config.load("prompts")["mcq"]["versions"]["mcq_v1"]["max_tokens"]
    assert 0 < plan.input_tokens < N * 1000


def test_missing_key_fails(fast, monkeypatch):
    monkeypatch.setattr(preflight.keys, "available", lambda: [])
    checks, plan = preflight.check("mcq", ["mockllm/model", "openai/some-model"], **OPTS)
    [keys] = [c for c in checks if c.name == "keys"]
    assert keys.level == "fail" and "openai/some-model" in keys.detail and "mockllm" not in keys.detail
    assert plan.calls == 2 * N


def test_unknown_prompt_version_fails(fast):
    lv = levels(preflight.check("mcq", ["mockllm/model"], prompt="mcq_v99", **OPTS)[0])
    assert lv["prompt"] == "fail"


def test_template_missing_a_field_fails(fast, monkeypatch):
    from raieval.run import datasets
    real = datasets.prompt_version
    monkeypatch.setattr(datasets, "prompt_version",
                        lambda stage, v=None: ("broken", {**real(stage, v)[1], "template": "Answer: {question}"}))
    [prompt] = [c for c in preflight.check("mcq", ["mockllm/model"], **OPTS)[0] if c.name == "prompt"]
    assert prompt.level == "fail" and "{choices}" in prompt.detail


def test_release_pin(demo_release):
    assert levels(preflight.check("mcq", ["mockllm/model"], **OPTS)[0])["pinned"] == "warn"     # no pin set
    demo_release["manifest_sha256"] = "0" * 64
    assert levels(preflight.check("mcq", ["mockllm/model"], **OPTS)[0])["pinned"] == "fail"
    demo_release["manifest_sha256"] = dataset.file_sha256(dataset.release_path() / "manifest.csv")
    assert levels(preflight.check("mcq", ["mockllm/model"], **OPTS)[0])["pinned"] == "ok"


def test_changed_release_fails(tmp_path, monkeypatch):
    import shutil
    root = tmp_path / "demo"
    shutil.copytree(dataset.release_path(), root)
    f = root / "mcq" / "age.jsonl"
    f.write_text(f.read_text().replace("shared calendar", "shared kalendar", 1))
    monkeypatch.setattr(dataset, "release_path", lambda release=None: root)
    [release] = [c for c in preflight.check("mcq", ["mockllm/model"], **OPTS)[0] if c.name == "release"]
    assert release.level == "fail" and "manifest hash" in release.detail


def test_repeat_and_expected_tokens_from_earlier_runs(fast, tmp_path):
    db = tmp_path / "r.sqlite"
    with sqlite3.connect(db) as con:
        con.execute("CREATE TABLE runs (model, stage, release, prompt_version, status, created)")
        con.execute("CREATE TABLE responses (model, stage, output_tokens)")
        con.execute("INSERT INTO runs VALUES ('mockllm/model', 'mcq', 'demo', 'mcq_v1', 'success', '2026-11-01T00')")
        con.executemany("INSERT INTO responses VALUES ('mockllm/model', 'mcq', ?)", [(100,), (300,)])
    checks, plan = preflight.check("mcq", ["mockllm/model", "mockllm/other"], db=db, **OPTS)
    [repeat] = [c for c in checks if c.name == "repeat"]
    assert repeat.level == "warn" and "2026-11-01" in repeat.detail
    assert plan.expected_output_tokens == 2 * N * 200        # other model falls back to the stage average
    assert "(other models)" in plan.basis


def test_run_stops_on_failed_check(fast, monkeypatch, tmp_path):
    monkeypatch.setattr(preflight.keys, "available", lambda: [])
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("must not ask"))
    assert preflight.main_run("mcq", ["openai/some-model"], tmp_path / "r.sqlite", **OPTS) == 1


def test_run_asks_then_runs_and_exports(fast, monkeypatch, tmp_path):
    db = tmp_path / "r.sqlite"
    monkeypatch.setattr("builtins.input", lambda _: "n")
    assert preflight.main_run("mcq", ["mockllm/model"], db, log_dir=tmp_path / "logs", **OPTS) == 1
    assert not db.exists()                                     # cancelled: nothing ran
    assert preflight.main_run("mcq", ["mockllm/model"], db, yes=True, log_dir=tmp_path / "logs", **OPTS) == 0
    with sqlite3.connect(db) as con:
        assert con.execute("SELECT COUNT(*), MIN(stage) FROM responses").fetchone() == (N, "mcq")
        args = json.loads(con.execute("SELECT task_args FROM runs").fetchone()[0])
        assert args["categories"] == "age" and args["lite"] is True


def test_pin_applies_only_to_the_configured_release(demo_release):
    demo_release.update(release="v9.9", manifest_sha256="0" * 64)     # another release is pinned
    [pinned] = [c for c in preflight.check("mcq", ["mockllm/model"], release="demo", **OPTS)[0] if c.name == "pinned"]
    assert pinned.level == "warn" and "not the release in config/dataset.yaml" in pinned.detail
