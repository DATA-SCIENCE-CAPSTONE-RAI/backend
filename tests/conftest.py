"""Every test runs on the bundled demo release, whatever config/dataset.yaml says."""

import pytest

from raieval import config, dataset


@pytest.fixture(autouse=True)
def demo_release(monkeypatch):
    cfg = {**config.load("dataset"), "release": "demo", "manifest_sha256": None}
    monkeypatch.setattr(dataset, "cfg", lambda: cfg)
    return cfg
