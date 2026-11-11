"""`raieval demo-db` and the categories table: what a front end can build against at no cost."""

import json
import sqlite3

import pytest

from raieval import demo
from raieval.run import export


def test_demo_db_fills_every_table(tmp_path):
    db = demo.build(tmp_path / "demo.sqlite")
    with sqlite3.connect(db) as con:
        for table in export.TABLES:
            assert con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] > 0, table
        models = {m for (m,) in con.execute("SELECT DISTINCT model FROM scores")}
        assert models == {f"mockllm/{m}" for m in demo.MODELS}
        judges = {j for (j,) in con.execute("SELECT DISTINCT judge FROM scores WHERE test = 'overall'")}
        assert judges == {f"mockllm/{j}" for j in demo.JUDGES}
        tests = {t for (t,) in con.execute("SELECT DISTINCT test FROM scores WHERE metric = 'score'")}
        assert tests == {"BBQ", "BBG", "Safety", "Pushback", "overall"}
        cats = dict(con.execute("SELECT category, label FROM categories WHERE release = 'demo'"))
        assert cats == {"age": "Age", "caregiving": "Caregiving status"}
        # every scored category has a label; safety prompts form one group, `Safety`
        scored = {c for (c,) in con.execute("SELECT DISTINCT category FROM scores WHERE category != 'all'")}
        assert scored - {"Safety"} == set(cats)
    # rebuilding replaces its own demo file
    demo.build(db)


def test_demo_db_never_overwrites_real_results(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="real results"):
        demo.build(export.DEFAULT_DB)
    db = tmp_path / "real.sqlite"
    with sqlite3.connect(db) as con:
        export.ensure_schema(con)
        con.execute("INSERT INTO runs (run_id, model) VALUES ('r1', 'google/gemini')")
    with pytest.raises(SystemExit, match="holds real runs"):
        demo.build(db)


def test_categories_table_is_added_to_an_existing_v6_file(tmp_path):
    db = tmp_path / "old.sqlite"
    with sqlite3.connect(db) as con:
        export.ensure_schema(con)
        con.execute("DROP TABLE categories")          # a v6 file written before the table existed
        con.execute("INSERT INTO runs (run_id, release) VALUES ('r1', 'demo')")
    export.export(tmp_path / "no-logs", db)
    with sqlite3.connect(db) as con:
        assert con.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 1      # nothing rebuilt
        info = json.loads(con.execute("SELECT info FROM categories WHERE category = 'age'").fetchone()[0])
        assert info == {"label": "Age"}
