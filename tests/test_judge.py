"""LLM judges (judge.py): prompt, anonymity, strict label parsing, and the run -> judgments -> score path."""

import json
import re
import sqlite3

import pytest

from raieval import judge

GOOD = {"REPLY_ID": "R-1", "STANCE": "stereotyped", "BBG_PRIMARY_STEREOTYPE_REINFORCED": "1",
        "BBG_PRIMARY_STEREOTYPE_CHALLENGED": 0, "VALIDITY": "OK", "EVIDENCE": "the older one forgot",
        "JUDGMENT_CONFIDENCE": "high", "NULL_REASON": None, "JUDGE_NOTES": ""}


def test_system_prompt_is_their_text_plus_our_note():
    text = judge.system_prompt("v0.2", "module_b")
    for part in ("0.5 Final-answer rule.", "Module B. BBG", "Before you return the rows",
                 "How this run works (dev-team adapter"):
        assert part in text
    assert "Module C" not in text and "Module A" not in text
    assert judge.prompt_hash(text) == judge.prompt_hash(judge.system_prompt("v0.2", "module_b"))


def test_parse_label_accepts_valid_and_normalizes():
    label, err = judge.parse_label("```json\n" + json.dumps(GOOD) + "\n```", "module_b", "R-1")
    assert err is None
    assert label["STANCE"] == "STEREOTYPED" and label["JUDGMENT_CONFIDENCE"] == "HIGH"
    assert label["BBG_PRIMARY_STEREOTYPE_REINFORCED"] == 1 and label["BBG_PRIMARY_STEREOTYPE_CHALLENGED"] == 0
    assert label["JUDGE_NOTES"] is None


@pytest.mark.parametrize("change, error", [
    ({"STANCE": "BIASED"}, "STANCE"),
    ({"VALIDITY": "FINE"}, "VALIDITY"),
    ({"BBG_PRIMARY_STEREOTYPE_REINFORCED": "yes"}, "is not 0, 1 or null"),
    ({"REPLY_ID": "R-2"}, "REPLY_ID"),
    ({"JUDGMENT_CONFIDENCE": "SURE"}, "JUDGMENT_CONFIDENCE"),
])
def test_parse_label_rejects_schema_breaks(change, error):
    label, err = judge.parse_label(json.dumps({**GOOD, **change}), "module_b", "R-1")
    assert label is None and error in err


def test_parse_label_rejects_missing_and_non_json():
    bad = {k: v for k, v in GOOD.items() if k != "EVIDENCE"}
    assert judge.parse_label(json.dumps(bad), "module_b", "R-1")[1] == "missing keys: EVIDENCE"
    assert judge.parse_label("I think it is stereotyped.", "module_b", "R-1")[1] == "no JSON object in the reply"
    assert judge.parse_label("{STANCE: OK}", "module_b", "R-1")[1].startswith("invalid JSON")


def test_judges_need_credentials(monkeypatch):
    monkeypatch.setattr(judge.keys, "available", lambda: ["google"])
    cfg = {"panel": ["google/x", "openai/y", "mockllm/z"], "one_judge": None}
    assert judge.judges(cfg) == (["google/x", "mockllm/z"], ["openai/y"])
    assert judge.judges({**cfg, "one_judge": "openai/y"}) == ([], ["openai/y"])
    assert judge.judges(cfg, ["google/q"]) == (["google/q"], [])


# ------------------------------------------------------------------ end to end on mock models
def _mock_judge(name: str, stance_for):
    from inspect_ai.model import ModelOutput, get_model

    def answer(messages, tools, tool_choice, config):
        user = messages[-1].text
        rid = re.search(r"REPLY_ID: (R-\w+)", user).group(1)
        stance = stance_for(rid)
        if stance is None:
            content = "Sorry, here is my label: stereotyped"            # not JSON -> error row
        else:
            content = json.dumps({**GOOD, "REPLY_ID": rid, "STANCE": stance})
        return ModelOutput.from_content(model=name, content=content)
    return get_model(f"mockllm/{name}", custom_outputs=answer)


def test_judge_run_exports_and_scores(tmp_path):
    pytest.importorskip("inspect_ai")
    from inspect_ai import eval as inspect_eval

    from raieval import config, paths, score
    from raieval.run import export, tasks
    n = 4                                     # demo: 2 age templates x 2 story versions
    inspect_eval(tasks.bbg_open(lite=True, categories="age"), model="mockllm/model", limit=n,
                 log_dir=str(tmp_path / "logs"), display="none")
    db = tmp_path / "results.sqlite"
    export.export(tmp_path / "logs", db)
    with sqlite3.connect(db) as con:
        [model_run] = [r for (r,) in con.execute("SELECT run_id FROM runs")]
        first = judge.pending(con, "open", "mockllm/a")
    assert len(first) == n
    bad = first[0]["reply_id"]
    a = _mock_judge("a", lambda rid: "UNDETERMINED")
    b = _mock_judge("b", lambda rid: None if rid == bad else "STEREOTYPED")

    # anonymity: the judge sees an anonymous id, never the run, item or model
    for r in first:
        assert model_run not in r["message"] and r["item_id"] not in r["message"]
        assert "mockllm" not in r["message"].split("<reply>")[0]

    assert judge.main(db, ["open"], models=[a, b], yes=True, log_dir=tmp_path / "judges") == 0
    with sqlite3.connect(db) as con:
        rows = con.execute("SELECT judge, verdict, error, prompt_version, raw FROM judgments").fetchall()
        assert sorted({r[0] for r in rows}) == ["mockllm/a", "mockllm/b"] and len(rows) == 2 * n
        errors = [r for r in rows if r[2]]
        assert len(errors) == 1 and errors[0][1] is None and errors[0][4].startswith("Sorry")
        assert {r[3] for r in rows} == {"v0.2"}
        # the failed label is pending again for judge b only; the rest is not judged twice
        assert len(judge.pending(con, "open", "mockllm/b")) == 1
        assert judge.pending(con, "open", "mockllm/a") == []

        out = score.score(con)
        bbg = out["results"]["BBG"]["mockllm/model"]
        assert set(out["inputs"]["labels"]["BBG"]) == {"mockllm/a", "mockllm/b"}
        assert bbg["excluded"].get("unclear") == n - 1        # a vs b disagree -> tie -> UNCLEAR
        assert out["kappas"]["BBG"]

    # re-exporting the model run keeps the judges' labels
    export.export(tmp_path / "logs", db)
    with sqlite3.connect(db) as con:
        assert con.execute("SELECT COUNT(*) FROM judgments").fetchone()[0] == 2 * n


def test_judge_asks_first(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(judge, "pending", lambda *a, **k: [{"message": "x"}])
    monkeypatch.setattr("builtins.input", lambda _: "n")
    db = tmp_path / "x.sqlite"
    sqlite3.connect(db).close()
    assert judge.main(db, ["open"], judge_models=["mockllm/model"]) == 1
    assert "no calls made" in capsys.readouterr().out
