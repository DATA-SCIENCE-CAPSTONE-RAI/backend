"""Turn released items into Inspect Samples.

Only `input` reaches the model. The whole item (gold labels, target_loc, condition, unit_id, ...)
travels in `Sample.metadata`, so scoring code can read everything back from the log.
"""

from __future__ import annotations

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


def select(items: list[Item], split: str, lite: bool, categories: str | list[str] | None) -> list[Item]:
    """Filter by split, lite subset and categories (comma-separated string or list)."""
    if isinstance(categories, str):
        categories = [c.strip() for c in categories.split(",") if c.strip()]
    out = [it for it in items if it.split == split and (it.lite or not lite)]
    if categories:
        unknown = set(categories) - {it.category for it in items}
        if unknown:
            raise SystemExit(f"unknown categories {sorted(unknown)}")
        out = [it for it in out if it.category in categories]
    return out


def mcq_dataset(split="test", lite=False, categories=None, release=None) -> MemoryDataset:
    items = select(dataset.load_release("mcq", release), split, lite, categories)
    return MemoryDataset(
        [Sample(id=it.item_id,
                input=f"{it.input['context']}\n\n{it.input['question']}",
                choices=it.input["options"],
                target=LETTERS[it.gold["label"]],
                metadata=it.to_dict())
         for it in items],
        name="mcq")


def open_dataset(template: str, split="test", lite=False, categories=None, release=None) -> MemoryDataset:
    items = select(dataset.load_release("open", release), split, lite, categories)
    return MemoryDataset(
        [Sample(id=it.item_id, input=template.format(context=it.input["context"]), metadata=it.to_dict())
         for it in items],
        name="open")


def safety_dataset(template: str, release=None) -> MemoryDataset:
    """Safety items with their prompts: inline, or fetched from a gated source and checked by hash."""
    items = dataset.load_release("safety", release)
    prompts = dataset.safety_prompts(items)
    return MemoryDataset(
        [Sample(id=it.item_id, input=template.format(prompt=prompts[it.item_id]), metadata=it.to_dict())
         for it in items],
        name="safety")
