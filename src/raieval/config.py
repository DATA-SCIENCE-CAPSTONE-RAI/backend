"""Load the YAML files in config/."""

from functools import cache

import yaml

from raieval.paths import CONFIG


@cache
def load(name: str) -> dict:
    """Load config/<name>.yaml, e.g. load("judges")."""
    with open(CONFIG / f"{name}.yaml") as f:
        return yaml.safe_load(f)
