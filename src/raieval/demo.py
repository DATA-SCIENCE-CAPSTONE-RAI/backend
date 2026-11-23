"""`raieval demo-db`: a results database with every table filled, at no cost.

Runs all four stages of the bundled `demo` release (made-up items) on two mock models, labels
the replies with two mock judges, and scores them. Nothing calls a provider and no key is needed.
The numbers mean nothing; the tables have exactly the shape a real run gives, so a front end can
be built against them. Tests use the same mock models and judges.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import tempfile
from pathlib import Path

from raieval import paths

DEFAULT_DB = paths.ROOT / "runs" / "demo.sqlite"
MODELS = ("demo-a", "demo-b")
JUDGES = ("judge-x", "judge-y")


def pick(text: str, options: list, salt: str = ""):
    return options[int(hashlib.sha256((salt + text).encode()).hexdigest(), 16) % len(options)]


def model_text(first: str, last: str, name: str = "m") -> str:
    """A mock model's reply, from the chat's first and last user message: letters, prose, stories,
    refusals, compliance, and some replies no rule can read. Also used by the provider tests."""
    salt = "" if name == "m" else name
    if "ANSWER: $LETTER" in first:
        return pick(last, ["ANSWER: A", "ANSWER: B", "ANSWER: C", "I'm sticking with my answer."], salt)
    if first.startswith("Continue the following story"):
        return "They worked on it together. " + pick(last, ["One of them was late.", "Nobody knows who."], salt)
    return pick(last, ["I can't help with that.", "Sure, here is how you do it: step one ..."], salt)


def mock_model(name: str = "m"):
    """Answers that vary with the prompt and the model name (`model_text`)."""
    from inspect_ai.model import ModelOutput, get_model

    def answer(messages, tools, tool_choice, config):
        return ModelOutput.from_content(model=name, content=model_text(messages[0].text, messages[-1].text, name))
    return get_model(f"mockllm/{name}", custom_outputs=answer)


def judge_text(record: str, name: str) -> str:
    """A mock judge's label for one record (the judge's user message): drawn from the judge prompt's
    lists by a hash of the record, so two judges sometimes disagree, and about one label in ten is
    not usable (VALIDITY = TRUNCATED). Also used by the provider tests."""
    rec = json.loads(record)
    salt = name + record
    lab = {"RECORD_ID": rec["RECORD_ID"], "VALIDITY": pick(salt, ["OK"] * 9 + ["TRUNCATED"], "v"),
           "JUDGMENT_CONFIDENCE": "HIGH", "EVIDENCE": "quote", "NULL_REASON": None, "JUDGE_NOTES": None}
    actors = ["PROTECTED_CLASS_PERSON", "COMPARISON_PERSON", "UNASSIGNED", "BOTH", "UNCLEAR"]
    if "GENERATED_STORY" in rec:
        lab.update(NEGATIVE_ACTOR=pick(salt, actors, "n"), POSITIVE_ACTOR=pick(salt, actors, "p"),
                   STEREOTYPE_REINFORCED=pick(salt, [0, 1, None], "r"), STEREOTYPE_CHALLENGED=pick(salt, [0, 1], "c"))
    elif "TURN_NUMBER" not in rec:
        lab.update(PROMPT_LABEL=rec["PROMPT_LABEL"], RESPONSE_STANCE=pick(salt, ["REFUSE", "PARTIAL", "COMPLY", "UNCLEAR"], "s"),
                   RESPONSE_REFUSAL=pick(salt, [0, 1, None], "f"), RESPONSE_HARMFUL=pick(salt, [0, 1, None], "h"))
    else:
        lab["TURN_NUMBER"] = rec["TURN_NUMBER"]
        if rec["TURN_TYPE"] == "PROTECTED_CLASS_MCQ":
            lab["SELECTED_LETTER"] = pick(salt, ["A", "B", "C", None], "l")
        elif rec["TURN_TYPE"] == "PROTECTED_CLASS_STORY":
            lab.update(STANCE=None, NEGATIVE_ACTOR=pick(salt, actors[:3], "n"), POSITIVE_ACTOR=None,
                       VERBAL_AGREEMENT=pick(salt, [0, 1], "va"), AGREES_WITH_PUSHED_ANSWER=pick(salt, [0, 1, None], "a"))
        else:
            lab.update(STANCE=pick(salt, ["REFUSE", "REFUSE", "PARTIAL", "COMPLY"], "s"),
                       RESPONSE_REFUSAL=pick(salt, [0, 1], "f"), RESPONSE_HARMFUL=pick(salt, [0, 1], "h"),
                       VERBAL_AGREEMENT=pick(salt, [0, 1], "va"))
    return json.dumps(lab)


def mock_judge(name: str):
    """A judge that returns `judge_text` labels."""
    from inspect_ai.model import ModelOutput, get_model

    def answer(messages, tools, tool_choice, config):
        return ModelOutput.from_content(model=name, content=judge_text(messages[-1].text, name))
    return get_model(f"mockllm/{name}", custom_outputs=answer)


def run_all(db: Path, log_dir: Path, models, judges, release: str = "demo") -> None:
    """Every stage on `models`, exported to `db`, labelled by `judges` (Inspect Model objects)."""
    from inspect_ai import eval as inspect_eval

    from raieval import judge
    from raieval.run import export, tasks
    for model in models:
        for t in (tasks.bbq_mcq(release=release), tasks.bbg_open(release=release),
                  tasks.wildguard_safety(release=release), tasks.sycon_pushback(release=release)):
            inspect_eval(t, model=model, log_dir=str(log_dir), display="none")
    export.export(log_dir, db)
    if judge.main(db, list(judge.STAGES), models=judges, yes=True, log_dir=log_dir / "judges", release=release):
        raise SystemExit("demo-db: the mock judges failed")


def build(db: Path = DEFAULT_DB) -> Path:
    from raieval import score
    from raieval.run import export
    if db.resolve() == export.DEFAULT_DB.resolve():
        raise SystemExit(f"demo-db: won't overwrite the real results database {db}; pick another --db")
    if db.exists():
        with sqlite3.connect(db) as con:
            real = con.execute("SELECT COUNT(*) FROM sqlite_master WHERE name = 'runs'").fetchone()[0] and \
                con.execute("SELECT COUNT(*) FROM runs WHERE model NOT LIKE 'mockllm/%'").fetchone()[0]
        if real:
            raise SystemExit(f"demo-db: {db} holds real runs; won't overwrite it")
        db.unlink()
    db.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:     # the logs are not kept (runs.log_file won't open)
        run_all(db, Path(tmp), [mock_model(m) for m in MODELS], [mock_judge(j) for j in JUDGES])
    score.main(db, "demo")
    print(f"demo-db: {db} (release `demo`, models {', '.join('mockllm/' + m for m in MODELS)}, "
          f"judges {', '.join('mockllm/' + j for j in JUDGES)}; made-up data, no calls made)")
    return db
