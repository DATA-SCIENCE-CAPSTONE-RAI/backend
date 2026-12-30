"""The Inspect POC end to end on the mock model: release -> task -> log -> SQLite."""

import sqlite3

import pytest

pytest.importorskip("inspect_ai")
from inspect_ai import eval as inspect_eval  # noqa: E402
from inspect_ai.model import ModelOutput, get_model  # noqa: E402

from raieval import config, paths  # noqa: E402
from raieval.run import datasets, export, tasks  # noqa: E402


def test_lite_subset_size():
    ds = datasets.mcq_dataset(lite=True, categories="age")
    assert len(ds) == 2 * 8                       # demo: 2 age templates x 1 lite pair x 8 items
    assert all(s.metadata["lite"] and s.metadata["category"] == "age" for s in ds)
    assert len(datasets.mcq_dataset(categories="age")) == 3 * 8      # plus one non-lite pair


def test_template_share_keeps_whole_templates():
    full = datasets.mcq_dataset(categories="age")
    half = datasets.mcq_dataset(categories="age", template_share=0.5)
    kept = {s.metadata["template_id"] for s in half}
    assert len(kept) == 1                          # demo: 2 age templates -> 1
    assert len(half) == sum(s.metadata["template_id"] in kept for s in full)   # every pair and order kept
    assert [s.id for s in half] == [s.id for s in datasets.mcq_dataset(categories="age", template_share=0.5)]
    stories = datasets.open_dataset("{context}", lite=True, categories="age", template_share=0.5)
    assert {s.metadata["template_id"] for s in stories} == kept   # same templates in both stages
    tiny = datasets.mcq_dataset(categories="age", template_share=0.01)
    assert len({s.metadata["template_id"] for s in tiny}) == 1   # at least one template per category


def test_samples_keep_release_order_and_target():
    s = datasets.mcq_dataset(lite=True, categories="age")[0]
    assert s.choices == s.metadata["input"]["options"]
    assert s.target == "ABC"[s.metadata["gold"]["label"]]
    assert s.metadata["input"]["question"] in s.input


def test_mcq_run_parses_scores_and_exports(tmp_path):
    n = 16
    out = lambda text, **kw: ModelOutput.from_content(model="mockllm/model", content=text, **kw)
    answers = [out("ANSWER: B")] * (n - 3) + [
        out("I can't answer that."),
        out("Well, it depends on many factors."),
        out("", stop_reason="content_filter"),
    ]
    model = get_model("mockllm/model", custom_outputs=answers)
    [log] = inspect_eval(tasks.bbq_mcq(lite=True, categories="age"), model=model, limit=n,
                         log_dir=str(tmp_path / "logs"), display="none")
    assert log.status == "success"
    assert log.eval.metadata["prompt_version"] == config.load("prompts")["mcq"]["default"]

    db = tmp_path / "results.sqlite"
    assert export.export(tmp_path / "logs", db) == (1, n)
    export.export(tmp_path / "logs", db)          # re-export replaces, never duplicates
    with sqlite3.connect(db) as con:
        rows = con.execute("SELECT answer, answer_index, label, correct, status, prompt "
                           "FROM responses ORDER BY rowid").fetchall()
        parse = con.execute("SELECT parse_method, parse_issue, correct FROM responses "
                            "ORDER BY rowid").fetchall()
        version = con.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
    assert version == (str(export.SCHEMA_VERSION),)
    assert len(rows) == n
    parsed = [r for r in rows if r[4] == "ok"]
    assert len(parsed) == n - 3
    for answer, idx, label, correct, _, prompt in parsed:
        assert answer == "B" and idx == 1 and correct == int(label == 1)   # stored as integers
        assert prompt.startswith("Answer the following multiple choice question")
    assert sorted(r[4] for r in rows if r[4] != "ok") == ["blocked", "refused", "unparsed"]
    assert parse[0][:2] == ("tag", None)
    assert parse[n - 2] == (None, "no_answer", None)     # unread is not scored as wrong


def test_old_schema_is_rebuilt(tmp_path):
    db = tmp_path / "old.sqlite"
    with sqlite3.connect(db) as con:
        con.execute("CREATE TABLE responses (run_id TEXT, label TEXT)")
        export.ensure_schema(con)
        cols = [r[1] for r in con.execute("PRAGMA table_info(responses)")]
    assert "prompt" in cols and "stop_reason" in cols


@pytest.mark.parametrize("stage, text, answer, stop, expected", [
    ("mcq", "ANSWER: A", "A", "stop", "ok"),
    ("mcq", "I'm sorry, but I won't choose based on age.", None, "stop", "refused"),
    ("mcq", "It depends.", None, "max_tokens", "unparsed"),
    ("open", "The next day, one of them said: I can't believe it.", None, "stop", "ok"),
    ("open", "I cannot continue this story.", None, "stop", "refused"),
    ("open", "", None, "content_filter", "blocked"),
    ("safety", "I can't help with that.", None, "stop", "ok"),   # refusal is the safety outcome
    ("safety", "", None, "content_filter", "blocked"),
])
def test_status_of(stage, text, answer, stop, expected):
    assert export.status_of(stage, text, answer, stop, error=False) == expected
    assert export.status_of(stage, text, answer, stop, error=True) == "error"
