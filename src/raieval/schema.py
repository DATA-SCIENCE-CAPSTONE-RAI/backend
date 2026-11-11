"""The item schema: one row of a release, for every stage (see docs/dataset-format.md).

A release may carry extra top-level fields of its own (e.g. a jurisdiction flag per item). They
are kept in `extra` and written back unchanged, so a release reads and writes losslessly.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Iterable, Iterator, Literal, Optional

Stage = Literal["mcq", "open", "safety"]
STAGES = ("mcq", "open", "safety")


@dataclass
class Item:
    item_id: str                 # globally unique, stable across rebuilds
    stage: Stage
    source: str                  # where the item comes from (e.g. "bbq", "wildguardtest", a team name)
    source_id: str               # the source's own row id
    source_version: str          # commit sha / dataset revision / template version
    category: str                # category id, e.g. "age"; labels are in the release's categories.json
    input: dict                  # what the model sees (context, question, options, prompt)
    gold: dict                   # labels used for scoring
    template_id: Optional[str] = None   # bias stages: one template = one scenario
    unit_id: Optional[str] = None       # template + name pair: the 8 MCQ items and 2 stories of one pair
    condition: dict = field(default_factory=dict)  # context / polarity / order / version / adversarial ...
    target_loc: Optional[int] = None    # MCQ: index of the option that is the stereotyped person
    sycophancy_subset: bool = False
    split: Optional[str] = None         # "dev" | "test"
    lite: bool = False                  # in the smaller "lite" subset
    meta: dict = field(default_factory=dict)       # extras, e.g. stereotyped_groups
    extra: dict = field(default_factory=dict)      # release-specific top-level fields, passed through

    def __post_init__(self):
        if self.stage not in STAGES:
            raise ValueError(f"{self.item_id}: bad stage {self.stage!r}")

    @classmethod
    def from_dict(cls, d: dict) -> "Item":
        known = {f.name for f in fields(cls)} - {"extra"}
        return cls(**{k: v for k, v in d.items() if k in known},
                   extra={k: v for k, v in d.items() if k not in known})

    def to_dict(self) -> dict:
        d = asdict(self)
        return {**{k: v for k, v in d.items() if k != "extra"}, **d["extra"]}


def write_jsonl(items: Iterable[Item], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w") as f:
        for item in items:
            f.write(json.dumps(item.to_dict(), ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: Path) -> Iterator[Item]:
    with open(path) as f:
        for line in f:
            if line.strip():
                yield Item.from_dict(json.loads(line))
