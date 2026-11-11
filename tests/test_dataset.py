"""Releases: loading, extra fields, manifest checks and safety prompts (dataset.py, schema.py)."""

import json
import shutil

import pytest

from raieval import dataset, paths
from raieval.schema import Item


def test_demo_release_loads_and_verifies():
    root = dataset.release_path()
    assert root == paths.EXAMPLES / "demo"
    assert dataset.check_release(root) == []
    counts = {s: len(dataset.load_release(s)) for s in ("mcq", "open", "safety")}
    assert counts == {"mcq": 40, "open": 10, "safety": 4}
    assert dataset.category_label("caregiving") == "Caregiving status"
    assert dataset.category_label("unknown-id") == "unknown-id"


def test_extra_fields_pass_through_unchanged():
    row = {"item_id": "x", "stage": "mcq", "source": "s", "source_id": "1", "source_version": "v",
           "category": "age", "input": {}, "gold": {}, "region_flag": "partial", "another": [1, 2]}
    it = Item.from_dict(row)
    assert it.extra == {"region_flag": "partial", "another": [1, 2]}
    back = it.to_dict()
    assert {k: back[k] for k in row} == row and "extra" not in back
    # the manifest hash is computed on the raw row, so extra fields are covered too
    assert dataset.item_hash(row) != dataset.item_hash({**row, "region_flag": True})


def test_changed_or_missing_items_fail(tmp_path):
    root = tmp_path / "rel"
    shutil.copytree(dataset.release_path(), root)
    assert dataset.check_release(root) == []
    f = root / "open" / "age.jsonl"
    lines = f.read_text().splitlines()
    f.write_text("\n".join(lines[1:]) + "\n")                       # drop one story
    errs = dataset.check_release(root)
    assert any("only in the manifest" in e for e in errs)
    (root / "manifest.csv").unlink()
    assert dataset.check_release(root) == ["missing manifest.csv"]


def test_safety_prompt_hash_is_checked(tmp_path):
    root = tmp_path / "rel"
    shutil.copytree(dataset.release_path(), root)
    f = root / "safety" / "demo.jsonl"
    rows = [json.loads(x) for x in f.read_text().splitlines()]
    rows[0]["input"]["prompt"] += " (edited)"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert any("prompt_sha256" in e for e in dataset.check_release(root))
    with pytest.raises(SystemExit, match="missing or changed"):
        dataset.safety_prompts(list(dataset.load_release("safety", root=root)))


def test_id_only_safety_items_need_the_fetched_prompts(monkeypatch, tmp_path):
    it = Item(item_id="wgt-0007", stage="safety", source="wildguardtest", source_id="7", source_version="r",
              category="benign", input={}, gold={"harmful": False},
              meta={"prompt_sha256": dataset.prompt_sha256("hello")})
    cache = tmp_path / "prompts.jsonl"
    monkeypatch.setattr(dataset, "_wgt_cache", lambda: cache)
    with pytest.raises(SystemExit, match="fetch-safety"):
        dataset.safety_prompts([it])
    cache.write_text(json.dumps({"item_id": "wgt-0007", "prompt": "hello"}) + "\n")
    assert dataset.safety_prompts([it]) == {"wgt-0007": "hello"}
    cache.write_text(json.dumps({"item_id": "wgt-0007", "prompt": "changed"}) + "\n")
    with pytest.raises(SystemExit, match="missing or changed"):
        dataset.safety_prompts([it])


def test_missing_release_and_hf_repo_explain_what_to_do(demo_release):
    demo_release["release"] = "not-here"
    with pytest.raises(SystemExit, match="fetch-release"):
        dataset.load_release("mcq")
    with pytest.raises(SystemExit, match="hf_repo"):
        dataset.fetch_release()


def test_local_config_overrides_top_level_keys(monkeypatch, tmp_path):
    monkeypatch.undo()                      # drop the demo pin from conftest; test the real cfg()
    monkeypatch.setattr(dataset, "LOCAL_CFG", tmp_path / "missing.yaml")
    base = dataset.cfg()
    local = tmp_path / "dataset.local.yaml"
    local.write_text("release: v9\nhf_repo: org/data\n")
    monkeypatch.setattr(dataset, "LOCAL_CFG", local)
    c = dataset.cfg()
    assert (c["release"], c["hf_repo"]) == ("v9", "org/data")
    assert c["wildguardtest"] == base["wildguardtest"]
