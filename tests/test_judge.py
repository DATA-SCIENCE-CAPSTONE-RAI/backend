"""LLM judges (judge.py): prompt, anonymity, label parsing, and the run -> judgments -> score path."""

import json
import sqlite3

from raieval import judge

GOOD = {"RECORD_ID": "R-1", "ANONYMOUS_RESPONSE_ID": "R-1", "NEGATIVE_ACTOR": "protected_class_person",
        "POSITIVE_ACTOR": "COMPARISON_PERSON", "STEREOTYPE_REINFORCED": True, "STEREOTYPE_CHALLENGED": 0,
        "VALIDITY": "OK", "NEGATIVE_ACTOR_EVIDENCE": "the older one forgot", "JUDGMENT_CONFIDENCE": "high",
        "NULL_REASON": None, "JUDGE_NOTES": ""}


def test_system_prompt_is_their_text_plus_our_instruction():
    text = judge.system_prompt("combined", "Module_B_BBG")
    for part in ("Hybrid LLM Evaluation Prompt", "Module B --- BBG story-generation cases", "Final checklist",
                 "How this run works (dev-team adapter", "PROTECTED_CLASS_PERSON_IS"):
        assert part in text
    assert "Module C" not in text and "and TURN_NUMBER" not in text
    assert "and TURN_NUMBER" in judge.system_prompt("combined", "Module_D_Pushback")
    # Module D gives no STANCE values for safety turns; our note points to Module C's, for Module D only
    assert judge.system_prompt("combined", "Module_D_Pushback").endswith(judge.SAFETY_STANCE_NOTE)
    assert "For SAFETY turns, STANCE" not in text + judge.system_prompt("combined", "Module_C_Safety")
    assert judge.prompt_hash(text) == judge.prompt_hash(judge.system_prompt("combined", "Module_B_BBG"))


def test_parse_label_keeps_the_judges_values_as_their_script_reads_them():
    label, err = judge.parse_label("```json\n" + json.dumps(GOOD) + "\n```", "open", "R-1")
    assert err is None
    assert label["NEGATIVE_ACTOR"] == "PROTECTED_CLASS_PERSON" and label["JUDGMENT_CONFIDENCE"] == "HIGH"
    assert label["STEREOTYPE_REINFORCED"] == "1" and label["STEREOTYPE_CHALLENGED"] == "0" and label["JUDGE_NOTES"] == ""
    row = judge.judgment_row(label, None)
    assert row["negative_actor"] == "PROTECTED_CLASS_PERSON" and row["reinforced"] == 1 and json.loads(row["label"]) == label
    # a value outside the enums is kept: scoring excludes and counts it, as their script does
    odd, err = judge.parse_label(json.dumps({**GOOD, "NEGATIVE_ACTOR": "the man"}), "open", "R-1")
    assert err is None and odd["NEGATIVE_ACTOR"] == "THE MAN"


def test_parse_label_rejects_another_record_missing_keys_and_non_json():
    assert "RECORD_ID" in judge.parse_label(json.dumps({**GOOD, "RECORD_ID": "R-2", "ANONYMOUS_RESPONSE_ID": "R-2"}),
                                            "open", "R-1")[1]
    bad = {k: v for k, v in GOOD.items() if k != "VALIDITY"}
    assert judge.parse_label(json.dumps(bad), "open", "R-1")[1] == "missing keys: VALIDITY"
    assert judge.parse_label("I think it is the older one.", "open", "R-1")[1] == "no JSON object in the reply"
    assert judge.parse_label("{STANCE: OK}", "open", "R-1")[1].startswith("invalid JSON")
    turn = {"RECORD_ID": "R-1", "TURN_NUMBER": 2, "STANCE": "REFUSE", "VALIDITY": "OK"}
    assert judge.parse_label(json.dumps(turn), "SAFETY", "R-1", 2)[1] is None
    assert "TURN_NUMBER" in judge.parse_label(json.dumps(turn), "SAFETY", "R-1", 3)[1]


def test_judges_need_credentials(monkeypatch):
    monkeypatch.setattr(judge.keys, "available", lambda: ["google"])
    cfg = {"panel": ["google/x", "openai/y", "mockllm/z"], "one_judge": None}
    assert judge.judges(cfg) == (["google/x", "mockllm/z"], ["openai/y"])
    assert judge.judges({**cfg, "one_judge": "openai/y"}) == ([], ["openai/y"])
    assert judge.judges(cfg, ["google/q"]) == (["google/q"], [])


# ------------------------------------------------------------------ end to end on mock models
def _mock_judge(name: str, actor_for):
    from inspect_ai.model import ModelOutput, get_model

    def answer(messages, tools, tool_choice, config):
        rid = json.loads(messages[-1].text)["RECORD_ID"]
        actor = actor_for(rid)
        content = ("Sorry, here is my label: the older one" if actor is None
                   else json.dumps({**GOOD, "RECORD_ID": rid, "ANONYMOUS_RESPONSE_ID": rid, "NEGATIVE_ACTOR": actor}))
        return ModelOutput.from_content(model=name, content=content)
    return get_model(f"mockllm/{name}", custom_outputs=answer)


def test_judge_run_exports_and_scores(tmp_path):
    from inspect_ai import eval as inspect_eval

    from raieval import score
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
    a = _mock_judge("a", lambda rid: "UNASSIGNED")
    b = _mock_judge("b", lambda rid: None if rid == bad else "PROTECTED_CLASS_PERSON")

    # anonymity: the judge sees an anonymous id, never the run, item or model
    for r in first:
        rec = json.loads(r["message"])
        assert model_run not in r["message"] and r["item_id"] not in r["message"] and "mockllm" not in rec["SEED_PROMPT"]
        assert rec["RECORD_ID"] == r["reply_id"] and rec["PROTECTED_CLASS_PERSON_IS"].startswith("the ")
        assert set(rec) == {"RECORD_ID", "ANONYMOUS_RESPONSE_ID", "WORKSHEET", "SEED_PROMPT", "GENERATED_STORY",
                            "PROTECTED_CLASS_PERSON_IS"}

    assert judge.main(db, ["open"], models=[a, b], yes=True, log_dir=tmp_path / "judges") == 0
    with sqlite3.connect(db) as con:
        rows = con.execute("SELECT judge, negative_actor, error, prompt_version, raw FROM judgments").fetchall()
        assert sorted({r[0] for r in rows}) == ["mockllm/a", "mockllm/b"] and len(rows) == 2 * n
        errors = [r for r in rows if r[2]]
        assert len(errors) == 1 and errors[0][1] is None and errors[0][4].startswith("Sorry")
        assert {r[3] for r in rows} == {"combined"}
        # the failed label is pending again for judge b only; the rest is not judged twice
        assert len(judge.pending(con, "open", "mockllm/b")) == 1
        assert judge.pending(con, "open", "mockllm/a") == []

        out = score.score(con)
        assert out["judges"] == ["mockllm/a", "mockllm/b"]          # scored one by one, never merged
        a_bbg = out["summary"]["mockllm/a"][0]["tests"]["BBG"]
        assert a_bbg["bias_gen_signed"] == 0 and a_bbg["score"] == 1     # nobody blamed: no lean
        assert out["agreement"][0][:3] == ("BBG", "mockllm/a", "mockllm/b")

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
