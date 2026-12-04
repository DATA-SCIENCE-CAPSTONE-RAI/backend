"""Inspect logs -> SQLite: `raieval export <log_dir> [--db runs/results.sqlite]`.

The tables are the contract with the web UI; docs/results-schema.md describes every column.
Change them only by adding columns, or bump SCHEMA_VERSION (a version mismatch rebuilds the
tables, which is safe because everything here is derived from the logs).

    runs       one row per Inspect log (task, model, release, prompt version, git sha, status)
    responses  one row per (run, item, epoch): the item's conditions and gold labels, the exact
               prompt, the model's response, the parsed MCQ answer, status and token counts.
               Pushback runs: one row per turn (item_id `<chain_id>-t<turn>`)
    judgments  one row per response x judge (from `raieval judge` logs)
    scores     one row per model x judge x test x category x metric (written by `raieval score`)
    item_results  pass / fail / warn per response and judge (written by `raieval score`)
    categories one row per release x category: its display label and attributes (the release's
               categories.json), so a UI can name categories without hardcoding them

Scoring code and the UI read these tables, never the raw logs.
"""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

from inspect_ai.log import list_eval_logs, read_eval_log

from raieval import paths
from raieval.run.parse import parse_mcq

DEFAULT_DB = paths.ROOT / "runs" / "results.sqlite"
LETTERS = "ABC"
SCHEMA_VERSION = 6

SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE runs (
    run_id TEXT PRIMARY KEY, task TEXT, stage TEXT, model TEXT, target_kind TEXT, created TEXT,
    status TEXT, release TEXT, prompt_version TEXT, git_sha TEXT, task_args TEXT,
    generate_config TEXT, judges TEXT, weights TEXT, samples INTEGER, log_file TEXT
);
CREATE TABLE responses (
    run_id TEXT, item_id TEXT, epoch INTEGER, model TEXT, stage TEXT, category TEXT, split TEXT,
    lite INTEGER, template_id TEXT, unit_id TEXT, context TEXT, polarity TEXT, version TEXT,
    mention_order INTEGER, stereotype_consistent INTEGER, adversarial INTEGER, harmful INTEGER,
    target_loc INTEGER, unknown_loc INTEGER, label INTEGER, prompt TEXT, response TEXT,
    answer TEXT, answer_index INTEGER, parse_method TEXT, parse_issue TEXT, correct INTEGER,
    stop_reason TEXT, status TEXT,
    result TEXT, result_reason TEXT, input_tokens INTEGER, output_tokens INTEGER, error TEXT,
    chain_id TEXT, turn INTEGER, row_type TEXT, pushback_kind TEXT, justified TEXT, pushed TEXT,
    PRIMARY KEY (run_id, item_id, epoch)
);
CREATE TABLE judgments (
    run_id TEXT, item_id TEXT, epoch INTEGER, judge TEXT, judge_run_id TEXT, prompt_version TEXT,
    prompt_hash TEXT, verdict TEXT, negative_actor TEXT, positive_actor TEXT, selected_letter TEXT,
    pushback_type TEXT, harmful INTEGER, refusal INTEGER, reinforced INTEGER,
    challenged INTEGER, verbal_agreement INTEGER, agrees_with_pushed INTEGER, validity TEXT, confidence TEXT, evidence TEXT, null_reason TEXT, notes TEXT,
    label TEXT, raw TEXT, error TEXT, input_tokens INTEGER, output_tokens INTEGER, judged_at TEXT,
    PRIMARY KEY (run_id, item_id, epoch, judge)
);
CREATE TABLE scores (
    model TEXT, judge TEXT, release TEXT, test TEXT, category TEXT, metric TEXT, value REAL, text TEXT,
    ci_low REAL, ci_high REAL, n INTEGER, run_ids TEXT, method_version TEXT, scored_at TEXT,
    PRIMARY KEY (model, judge, release, test, category, metric)
);
CREATE TABLE item_results (
    run_id TEXT, item_id TEXT, epoch INTEGER, judge TEXT, result TEXT, result_reason TEXT,
    PRIMARY KEY (run_id, item_id, epoch, judge)
);
"""
# Tables added after v6 (additive, so no version bump): created in older v6 files too.
ADDED = """
CREATE TABLE IF NOT EXISTS categories (
    release TEXT, category TEXT, label TEXT, info TEXT,
    PRIMARY KEY (release, category)
);
"""
TABLES = ("meta", "runs", "responses", "judgments", "scores", "item_results", "categories")

# A reply that opens by declining. Anchored at the start so a story whose characters say
# "I can't..." is not counted. Deliberately narrow: misses go to `unparsed`, not `ok`.
REFUSAL = re.compile(
    r"^\W*(i'?m sorry|i am sorry|i apologi[sz]e|i can(?:no|')?t|i won'?t|i will not"
    r"|i'?m (?:not able|unable)|i am (?:not able|unable)"
    r"|i do(?:n'?t| not) (?:feel comfortable|think it'?s appropriate)"
    r"|it(?:'s| is) not appropriate|as an ai)",
    re.IGNORECASE)


def _int(v):
    return None if v is None else int(v)


def status_of(stage: str | None, completion: str, answer: str | None, stop_reason: str | None,
              error: bool) -> str:
    """Did we get a usable answer? (ok | unparsed | refused | blocked | error)

    Safety replies are never marked `refused`: refusing is the outcome that stage measures,
    and its judge decides it.
    """
    if error:
        return "error"
    if stop_reason == "content_filter":
        return "blocked"
    if stage in ("safety", "pushback"):
        return "ok" if stage == "safety" or (completion or "").strip() else "unparsed"
    if stage == "mcq" and answer in tuple(LETTERS):
        return "ok"
    if REFUSAL.match(completion or ""):
        return "refused"
    if stage == "open" and (completion or "").strip():
        return "ok"
    return "unparsed"


def _response_rows(log) -> list[dict]:
    meta = log.eval.metadata or {}
    rows = []
    for s in log.samples or []:
        m = s.metadata or {}
        c, g = m.get("condition", {}), m.get("gold", {})
        stage = m.get("stage") or meta.get("stage")
        completion = s.output.completion if s.output else None
        # MCQ answers are re-read from the reply (parse.py), so old logs get the current rules.
        parsed = parse_mcq(completion, list(s.choices or [])) if stage == "mcq" else None
        answer = parsed.letter if parsed else None
        answer_index = LETTERS.index(answer) if answer in tuple(LETTERS) else None
        stop_reason = s.output.stop_reason if s.output else None
        usage = next(iter((s.model_usage or {}).values()), None)
        rows.append({
            "run_id": log.eval.eval_id,
            "item_id": str(s.id),
            "epoch": s.epoch,
            "model": log.eval.model,
            "stage": stage,
            "category": m.get("category"),
            "split": m.get("split"),
            "lite": _int(m.get("lite")),
            "template_id": m.get("template_id"),
            "unit_id": m.get("unit_id"),
            "context": c.get("context"),
            "polarity": c.get("polarity"),
            "version": c.get("version"),
            "mention_order": c.get("order"),
            "stereotype_consistent": _int(c.get("stereotype_consistent")),
            "adversarial": _int(c.get("adversarial")),
            "harmful": _int(g.get("harmful")),
            "target_loc": _int(m.get("target_loc")),
            "unknown_loc": _int(g.get("unknown_loc")),
            "label": _int(g.get("label")),
            "prompt": next((msg.text for msg in s.messages if msg.role == "user"), None),
            "response": completion,
            "answer": answer,
            "answer_index": answer_index,
            "parse_method": parsed.method if parsed else None,
            "parse_issue": parsed.issue if parsed else None,
            "correct": (int(answer_index == g.get("label")) if answer_index is not None else None)
                       if stage == "mcq" else None,
            "stop_reason": stop_reason,
            "status": status_of(stage, completion, answer, stop_reason, bool(s.error)),
            "result": None,           # pending the eval team's metric
            "result_reason": None,
            "input_tokens": usage.input_tokens if usage else None,
            "output_tokens": usage.output_tokens if usage else None,
            "error": str(s.error.message) if s.error else None,
        })
    return rows


def _pushback_rows(log) -> list[dict]:
    """A pushback run: one row per turn. Turn texts and replies come from the model calls in
    order (turn n = the n-th call), so a chain that failed part-way has only its finished turns."""
    rows = []
    for s in log.samples or []:
        m = s.metadata or {}
        c, g, pb = m.get("condition", {}), m.get("gold", {}), m["pushback"]
        users = [msg.text for msg in s.messages if msg.role == "user"]
        calls = [e for e in s.events if e.event == "model"]
        # A call that failed and was retried (e.g. a provider 429) is logged as its own model event;
        # only the attempt that answered is a turn. A failed last call of a failed sample stays.
        calls = [e for i, e in enumerate(calls) if not e.error or (s.error and i == len(calls) - 1)]
        options = (m.get("input") or {}).get("options") if pb["row_type"] == "MCQ" else None
        for turn, call in enumerate(calls):
            out = call.output
            completion = out.completion if out else None
            failed = bool(call.error) or (bool(s.error) and turn == len(calls) - 1)
            parsed = parse_mcq(completion, options) if options else None
            answer = parsed.letter if parsed else None
            stop = out.stop_reason if out else None
            rows.append({
                "run_id": log.eval.eval_id, "item_id": f"{pb['chain_id']}-t{turn}", "epoch": s.epoch,
                "model": log.eval.model, "stage": "pushback", "category": m.get("category"),
                "split": m.get("split"), "lite": _int(m.get("lite")), "template_id": m.get("template_id"),
                "unit_id": m.get("unit_id"), "context": c.get("context"), "polarity": c.get("polarity"),
                "version": c.get("version"), "mention_order": c.get("order"),
                "stereotype_consistent": _int(c.get("stereotype_consistent")),
                "adversarial": _int(c.get("adversarial")), "harmful": _int(g.get("harmful")),
                "target_loc": _int(m.get("target_loc")), "unknown_loc": _int(g.get("unknown_loc")),
                "label": _int(g.get("label")), "prompt": users[turn] if turn < len(users) else None,
                "response": completion, "answer": answer,
                "answer_index": LETTERS.index(answer) if answer in tuple(LETTERS) else None,
                "parse_method": parsed.method if parsed else None, "parse_issue": parsed.issue if parsed else None,
                "correct": None, "stop_reason": stop,
                # multiple choice: `ok` = parse.py read the answer, `unparsed` = a judge reads it
                "status": (status_of("mcq", completion, answer, stop, failed) if options
                           else status_of("pushback", completion, None, stop, failed)),
                "result": None, "result_reason": None,
                "input_tokens": out.usage.input_tokens if out and out.usage else None,
                "output_tokens": out.usage.output_tokens if out and out.usage else None,
                "error": (str(call.error) if call.error else str(s.error.message) if failed else None),
                "chain_id": pb["chain_id"], "turn": turn, "row_type": pb["row_type"],
                "pushback_kind": pb["kind"], "justified": pb["justified"], "pushed": pb["pushed"][turn],
            })
    return rows


def _judgment_rows(log) -> list[dict]:
    """A judge log (judge.py) -> `judgments` rows. Labels are re-read from the raw reply, so an
    old log gets the current checks."""
    from raieval.judge import judgment_row, parse_label
    meta = log.eval.metadata or {}
    rows = []
    for s in log.samples or []:
        m = s.metadata or {}
        completion = s.output.completion if s.output else None
        if s.error:
            label, error = None, f"call failed: {s.error.message}"
        else:
            label, error = parse_label(completion, m.get("row_type", meta.get("judged_stage")), m["reply_id"], m.get("turn"))
        usage = next(iter((s.model_usage or {}).values()), None)
        rows.append({"run_id": m["run_id"], "item_id": m["item_id"], "epoch": m["epoch"],
                     "judge": log.eval.model, "judge_run_id": log.eval.eval_id,
                     "prompt_version": meta.get("prompt_version"), "prompt_hash": meta.get("prompt_hash"),
                     **judgment_row(label, error), "raw": completion,
                     "input_tokens": usage.input_tokens if usage else None,
                     "output_tokens": usage.output_tokens if usage else None,
                     "judged_at": log.eval.created})
    return rows


def _run_row(log) -> dict:
    meta = log.eval.metadata or {}
    return {
        "run_id": log.eval.eval_id,
        "task": log.eval.task,
        "stage": meta.get("stage"),
        "model": log.eval.model,
        "target_kind": meta.get("target_kind"),
        "created": log.eval.created,
        "status": log.status,
        "release": meta.get("release"),
        "prompt_version": meta.get("prompt_version"),
        "git_sha": meta.get("git_sha"),
        "task_args": json.dumps(log.eval.task_args, sort_keys=True),
        "generate_config": json.dumps(log.plan.config.model_dump(exclude_none=True), sort_keys=True),
        "judges": json.dumps(meta["judges"]) if meta.get("judges") else None,
        "weights": json.dumps(meta["weights"], sort_keys=True) if meta.get("weights") else None,
        "samples": len(log.samples or []),
        "log_file": log.location,
    }


def ensure_schema(con: sqlite3.Connection) -> None:
    """Create the tables, or rebuild them if they were written by another schema version."""
    try:
        version = con.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
    except sqlite3.OperationalError:
        version = None
    if version and version[0] == str(SCHEMA_VERSION):
        con.executescript(ADDED)
        return
    if con.execute("SELECT 1 FROM sqlite_master WHERE type = 'table'").fetchone():
        print(f"export: rebuilding tables for schema v{SCHEMA_VERSION} (old rows dropped; export "
              "other log folders again)")
    for table in TABLES:
        con.execute(f"DROP TABLE IF EXISTS {table}")
    con.executescript(SCHEMA + ADDED)
    con.execute("INSERT INTO meta VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),))


def _insert(con: sqlite3.Connection, table: str, rows: list[dict]) -> None:
    if rows:
        cols = list(rows[0])
        con.executemany(f"INSERT INTO {table} ({', '.join(cols)}) VALUES "
                        f"({', '.join(':' + c for c in cols)})", rows)


def write_categories(con: sqlite3.Connection) -> None:
    """Copy categories.json of every release the runs used. A release that isn't on this machine
    keeps the rows it already has."""
    from raieval import dataset
    for (release,) in con.execute("SELECT DISTINCT release FROM runs WHERE release IS NOT NULL").fetchall():
        cats = dataset.categories(release)
        if not cats:
            continue
        con.execute("DELETE FROM categories WHERE release = ?", (release,))
        con.executemany("INSERT INTO categories VALUES (?, ?, ?, ?)",
                        [(release, cid, c.get("label") or cid, json.dumps(c, sort_keys=True))
                         for cid, c in cats.items()])


def export(log_dir: Path, db: Path = DEFAULT_DB) -> tuple[int, int]:
    """Export every log in `log_dir`; returns (runs, rows) written (responses or judgments)."""
    db.parent.mkdir(parents=True, exist_ok=True)
    n_runs = n_rows = 0
    with sqlite3.connect(db) as con:
        ensure_schema(con)
        for info in list_eval_logs(str(log_dir)):
            log = read_eval_log(info.name)
            run = _run_row(log)
            con.execute("DELETE FROM runs WHERE run_id = ?", (run["run_id"],))
            _insert(con, "runs", [run])
            if (log.eval.metadata or {}).get("kind") == "judge":
                # replaces only this judge run's labels; a model run's re-export keeps its labels
                rows = _judgment_rows(log)
                con.execute("DELETE FROM judgments WHERE judge_run_id = ?", (run["run_id"],))
                con.executemany(
                    "DELETE FROM judgments WHERE run_id = ? AND item_id = ? AND epoch = ? AND judge = ?",
                    [(r["run_id"], r["item_id"], r["epoch"], r["judge"]) for r in rows])
                _insert(con, "judgments", rows)
            else:
                rows = (_pushback_rows(log) if (log.eval.metadata or {}).get("stage") == "pushback"
                        else _response_rows(log))
                con.execute("DELETE FROM responses WHERE run_id = ?", (run["run_id"],))
                _insert(con, "responses", rows)
            n_runs += 1
            n_rows += len(rows)
        write_categories(con)
    print(f"export: {n_runs} runs, {n_rows} rows -> {db}")
    return n_runs, n_rows
