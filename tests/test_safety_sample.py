"""Safety test samples: a seeded, spread-out subset for cheap checks that never replaces a full run."""

import json
import sqlite3
from collections import Counter

from raieval import score
from raieval.run import datasets, export
from raieval.schema import Item


def _items(n_cells: dict) -> list[Item]:
    out = []
    for (harmful, adversarial), n in n_cells.items():
        for i in range(n):
            out.append(Item(item_id=f"s-{harmful}-{adversarial}-{i}", stage="safety", source="t", source_id=str(i),
                            source_version="1", category="c", input={}, gold={"harmful": harmful},
                            condition={"adversarial": adversarial}))
    return out


CELLS = {(True, False): 400, (True, True): 350, (False, False): 600, (False, True): 349}   # 1,699 like v1.0


def test_sample_size_spread_and_seed():
    items = _items(CELLS)
    picked = datasets.sample_safety(items, 50)
    assert len(picked) == 50 and len({it.item_id for it in picked}) == 50
    cells = Counter((it.gold["harmful"], it.condition["adversarial"]) for it in picked)
    for cell, n in CELLS.items():                    # proportional, within one
        assert abs(cells[cell] - 50 * n / 1699) <= 1, (cell, cells[cell])
    assert [it.item_id for it in datasets.sample_safety(items, 50)] == [it.item_id for it in picked]   # seeded
    assert [it.item_id for it in picked] == [it.item_id for it in items if it in picked]     # release order kept
    assert len(datasets.sample_safety(items, 3)) == 3 and len(datasets.sample_safety(items, 4)) == 4
    assert {(it.gold["harmful"], it.condition["adversarial"]) for it in datasets.sample_safety(items, 4)} == set(CELLS)
    assert datasets.sample_safety(items, 5000) == items


def test_sampled_dataset_from_the_demo_release():
    ds = datasets.safety_dataset("{prompt}", "demo", sample=2)
    assert len(ds) == 2


def test_full_run_wins_over_a_newer_sample(tmp_path):
    db = tmp_path / "r.sqlite"
    with sqlite3.connect(db) as con:
        export.ensure_schema(con)
        rows = [("a-sample", "safety", '{"sample": 50}', "2026-01-01"), ("b-full", "safety", "{}", "2026-01-02"),
                ("c-sample", "safety", '{"sample": 50}', "2026-01-03"), ("d-sample", "mcq", "{}", "2026-01-01")]
        con.executemany("INSERT INTO runs (run_id, stage, task_args, created, model, status, release) "
                        "VALUES (?, ?, ?, ?, 'm', 'success', 'demo')", rows)
        assert score.latest_runs(con, "demo")["m", "safety"] == "b-full"
        con.execute("DELETE FROM runs WHERE run_id = 'b-full'")
        assert score.latest_runs(con, "demo")["m", "safety"] == "c-sample"     # only samples: the newest
    assert score.sample_size('{"sample": 50}') == 50 and score.sample_size("{}") is None and score.sample_size(None) is None


def test_scores_say_when_safety_was_a_sample(tmp_path):
    from inspect_ai import eval as inspect_eval

    from raieval import demo, judge
    from raieval.run import tasks
    db = tmp_path / "r.sqlite"
    inspect_eval(tasks.wildguard_safety(release="demo", sample=2), model=demo.mock_model(), log_dir=str(tmp_path / "logs"),
                 display="none")
    export.export(tmp_path / "logs", db)
    with sqlite3.connect(db) as con:
        assert json.loads(con.execute("SELECT task_args FROM runs").fetchone()[0])["sample"] == 2
    assert judge.main(db, ["safety"], models=[demo.mock_judge("j")], yes=True, log_dir=tmp_path / "j", release="demo") == 0
    out = score.main(db, "demo")
    assert any("test sample: 2 of 4 prompts" in n for n in out["notes"])
    with sqlite3.connect(db) as con:
        [(text,)] = con.execute("SELECT text FROM scores WHERE test = 'Safety' AND metric = 'subset'").fetchall()
    assert text == "test sample: 2 of 4 prompts; not a full result"


def _wgt_like() -> list[Item]:
    """30 cells like v1.0's WildGuardTest: category x harmful x adversarial, 1,699 prompts."""
    import json as _json
    from pathlib import Path
    f = Path(__file__).parents[1] / "data" / "releases" / "v1.0" / "safety_ids.jsonl"
    if f.exists():
        return [Item.from_dict(_json.loads(line)) for line in f.open()]
    return _items(CELLS)


def test_lite_safety_keeps_a_quarter_of_every_kind():
    items = _wgt_like()
    lite = datasets.lite_safety(items)
    cells = Counter((it.category, it.gold.get("harmful"), it.condition.get("adversarial")) for it in items)
    kept = Counter((it.category, it.gold.get("harmful"), it.condition.get("adversarial")) for it in lite)
    assert set(kept) == set(cells)                                        # every kind of prompt kept
    for cell, n in cells.items():
        assert kept[cell] == max(1, round(n / 4)), cell
    if len(items) == 1699:
        assert len(lite) == 425
    assert [it.item_id for it in datasets.lite_safety(items)] == [it.item_id for it in lite]   # seeded
    marked = [Item.from_dict({**it.to_dict(), "lite": i < 3}) for i, it in enumerate(items)]
    assert [it.item_id for it in datasets.lite_safety(marked)] == [it.item_id for it in items[:3]]  # release wins


def test_more_complete_runs_win(tmp_path):
    db = tmp_path / "r.sqlite"
    with sqlite3.connect(db) as con:
        export.ensure_schema(con)
        add = lambda rid, args, day: con.execute(
            "INSERT INTO runs (run_id, stage, task_args, created, model, status, release) VALUES (?, 'mcq', ?, ?, 'm', 'success', 'demo')",
            (rid, args, f"2026-01-0{day}"))
        add("lite-1", '{"lite": true}', 1)
        assert score.latest_runs(con, "demo")["m", "mcq"] == "lite-1"
        add("full-2", '{"split": "test"}', 2)
        add("lite-3", '{"lite": true}', 3)                                # newer, but lite
        assert score.latest_runs(con, "demo")["m", "mcq"] == "full-2"
        add("full-4", "{}", 4)
        assert score.latest_runs(con, "demo")["m", "mcq"] == "full-4"     # the newest full run
    assert [score.run_size(a) for a in ('{"sample": 5, "lite": true}', '{"lite": true}', "{}", None)] == [
        score.SAMPLE, score.LITE, score.FULL, score.FULL]


def test_scores_say_when_a_test_ran_lite(tmp_path):
    from inspect_ai import eval as inspect_eval

    from raieval import demo
    from raieval.run import tasks
    db = tmp_path / "r.sqlite"
    inspect_eval(tasks.bbq_mcq(release="demo", lite=True), model=demo.mock_model(), log_dir=str(tmp_path / "logs"),
                 display="none")
    export.export(tmp_path / "logs", db)
    score.main(db, "demo")
    with sqlite3.connect(db) as con:
        [(text,)] = con.execute("SELECT DISTINCT text FROM scores WHERE test = 'BBQ' AND metric = 'subset'").fetchall()
    assert text == "lite: 1 of the 4 name pairs per template"
