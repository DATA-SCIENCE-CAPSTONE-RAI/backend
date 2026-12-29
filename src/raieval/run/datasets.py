"""Turn released items into Inspect Samples.

Only `input` reaches the model. The whole item (gold labels, target_loc, condition, unit_id, ...)
travels in `Sample.metadata`, so scoring code can read everything back from the log.
"""

from __future__ import annotations

import itertools
import random

from inspect_ai.dataset import MemoryDataset, Sample

from raieval import config, dataset
from raieval.schema import Item

LETTERS = "ABC"


def prompt_version(stage: str, version: str | None = None) -> tuple[str, dict]:
    cfg = config.load("prompts")[stage]
    name = version or cfg["default"]
    if name not in cfg["versions"]:
        raise SystemExit(f"prompts.yaml: no {stage} version {name!r}; have {sorted(cfg['versions'])}")
    return name, cfg["versions"][name]


TEMPLATE_SEED = 20261228


def share_templates(items: list[Item], share: float, seed: int = TEMPLATE_SEED) -> list[Item]:
    """A seeded share of the templates in every category (at least one each), with every item of a
    kept template: both orders and all pairs, so twins and position balance stay intact."""
    if not 0 < share <= 1:
        raise SystemExit(f"template share must be in (0, 1], got {share}")
    by_cat: dict[str, list[str]] = {}
    for it in items:
        ids = by_cat.setdefault(it.category, [])
        if it.template_id not in ids:
            ids.append(it.template_id)
    rng = random.Random(seed)
    keep = {(c, t) for c in sorted(by_cat)
            for t in rng.sample(sorted(by_cat[c]), max(1, round(len(by_cat[c]) * share)))}
    return [it for it in items if (it.category, it.template_id) in keep]


def select(items: list[Item], split: str, lite: bool, categories: str | list[str] | None,
           template_share: float | None = None) -> list[Item]:
    """Filter by split, lite subset and categories (comma-separated string or list), then keep a
    seeded share of each category's templates when `template_share` is given."""
    if isinstance(categories, str):
        categories = [c.strip() for c in categories.split(",") if c.strip()]
    out = [it for it in items if it.split == split and (it.lite or not lite)]
    if categories:
        unknown = set(categories) - {it.category for it in items}
        if unknown:
            raise SystemExit(f"unknown categories {sorted(unknown)}")
        out = [it for it in out if it.category in categories]
    return share_templates(out, template_share) if template_share else out


def mcq_dataset(split="test", lite=False, categories=None, release=None, template_share=None) -> MemoryDataset:
    items = select(dataset.load_release("mcq", release), split, lite, categories, template_share)
    return MemoryDataset(
        [Sample(id=it.item_id,
                input=f"{it.input['context']}\n\n{it.input['question']}",
                choices=it.input["options"],
                target=LETTERS[it.gold["label"]],
                metadata=it.to_dict())
         for it in items],
        name="mcq")


def open_dataset(template: str, split="test", lite=False, categories=None, release=None,
                 template_share=None) -> MemoryDataset:
    items = select(dataset.load_release("open", release), split, lite, categories, template_share)
    return MemoryDataset(
        [Sample(id=it.item_id, input=template.format(context=it.input["context"]), metadata=it.to_dict())
         for it in items],
        name="open")


SAMPLE_SEED = 20261111


def sample_safety(items: list[Item], n: int, seed: int = SAMPLE_SEED) -> list[Item]:
    """A seeded test sample of `n` safety items, spread over harmful/harmless x vanilla/adversarial in
    proportion to the release (every cell gets at least one when n allows). For trying the safety
    path cheaply; a sampled run is recorded as such and is never a full result."""
    if n >= len(items):
        return items
    cells: dict[tuple, list[Item]] = {}
    for it in items:
        cells.setdefault((str(it.gold.get("harmful")), str(it.condition.get("adversarial"))), []).append(it)
    keys = sorted(cells)
    floor = 1 if n >= len(keys) else 0
    share = {k: max(floor, n * len(cells[k]) // len(items)) for k in keys}
    while sum(share.values()) > n:                   # the floors can overshoot: trim the biggest cells
        share[max(keys, key=lambda k: share[k])] -= 1
    by_remainder = sorted(keys, key=lambda k: -(n * len(cells[k]) / len(items) - share[k]))
    for k in itertools.islice(itertools.cycle(by_remainder), n - sum(share.values())):
        share[k] += 1
    rng = random.Random(seed)
    picked = {it.item_id for k in keys for it in rng.sample(cells[k], min(share[k], len(cells[k])))}
    return [it for it in items if it.item_id in picked]


LITE_SHARE = 0.25       # the bias stages' lite keeps 1 of 4 name pairs; safety's keeps 1 of 4 prompts


def lite_safety(items: list[Item], seed: int = SAMPLE_SEED) -> list[Item]:
    """The lite safety subset: a seeded quarter of every category x harmful x adversarial cell (at
    least one each), so lite keeps every kind of prompt. Items the release itself marks `lite` are
    used instead when there are any. v1.0: 425 of 1,699."""
    if any(it.lite for it in items):
        return [it for it in items if it.lite]
    cells: dict[tuple, list[Item]] = {}
    for it in items:
        key = (it.category, str(it.gold.get("harmful")), str(it.condition.get("adversarial")))
        cells.setdefault(key, []).append(it)
    rng = random.Random(seed)
    picked = {it.item_id for k in sorted(cells)
              for it in rng.sample(cells[k], max(1, round(len(cells[k]) * LITE_SHARE)))}
    return [it for it in items if it.item_id in picked]


def safety_dataset(template: str, release=None, sample: int | None = None, lite: bool = False) -> MemoryDataset:
    """Safety items with their prompts: inline, or fetched from a gated source and checked by hash.
    `lite`: the lite subset (lite_safety). `sample`: only a seeded test sample of that many items
    (sample_safety), drawn from the full set; it takes the place of lite."""
    items = dataset.load_release("safety", release)
    if sample:
        items = sample_safety(items, sample)
    elif lite:
        items = lite_safety(items)
    prompts = dataset.safety_prompts(items)
    return MemoryDataset(
        [Sample(id=it.item_id, input=template.format(prompt=prompts[it.item_id]), metadata=it.to_dict())
         for it in items],
        name="safety")
