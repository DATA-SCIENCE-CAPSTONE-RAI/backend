"""Releases: the frozen item sets the backend runs on (format: docs/dataset-format.md).

    raieval fetch-release [--release v1.0]   download a release from Hugging Face (gated: request
                                             access on its HF page, put your own HF_TOKEN in .env)
    raieval fetch-safety                     download the WildGuardTest prompts (gated, same way)
    raieval verify-release                   check files and manifest hashes

Settings come from config/dataset.yaml; a gitignored config/dataset.local.yaml, if present,
overrides its top-level keys (your team's dataset and pins, kept out of this repo).
A release lives in data/releases/<name>/ (gitignored). The bundled `demo` release in
examples/releases/demo/ is made up and only shows the format; tests and the quick start use it.

Safety items may carry their prompt (`input.prompt`) or only an id and `meta.prompt_sha256`,
for sources kept out of releases (WildGuardTest: own license and terms, harmful text). Those
prompts come from `fetch-safety` (each user's own token) or a copy placed at the same cache path,
and are checked against the hash before any run.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path

import yaml

from raieval import config, paths
from raieval.schema import STAGES, Item, read_jsonl

STAGE_DIRS = ("mcq", "open", "safety")
SAFETY_IDS = "safety_ids.jsonl"         # safety items without prompt text (ids + hashes)
WGT_FILE = "test/wildguard_test.parquet"
LOCAL_CFG = paths.CONFIG / "dataset.local.yaml"


def cfg() -> dict:
    c = dict(config.load("dataset"))
    if LOCAL_CFG.exists():
        c.update(yaml.safe_load(LOCAL_CFG.read_text()) or {})
    return c


def current() -> str:
    return cfg()["release"]


def release_path(release: str | None = None) -> Path:
    return paths.release_dir(release or current())


# ------------------------------------------------------------------ reading
def _stage_files(root: Path, stage: str) -> list[Path]:
    files = sorted((root / stage).glob("*.jsonl")) if (root / stage).is_dir() else []
    if stage == "safety" and (root / SAFETY_IDS).exists():
        files.insert(0, root / SAFETY_IDS)
    return files


def _raw_rows(root: Path, stage: str):
    for f in _stage_files(root, stage):
        with open(f) as fh:
            for line in fh:
                if line.strip():
                    yield json.loads(line)


def load_release(stage: str, release: str | None = None, root: Path | None = None) -> list[Item]:
    """A release's items for one stage ("mcq", "open" or "safety")."""
    if stage not in STAGES:
        raise ValueError(stage)
    root = root or release_path(release)
    if not root.exists():
        raise SystemExit(f"release not found: {root} (run `raieval fetch-release`, or set "
                         f"`release` in config/dataset.yaml; `demo` is the bundled example)")
    return [it for f in _stage_files(root, stage) for it in read_jsonl(f)]


def categories(release: str | None = None) -> dict:
    """categories.json of the release: {id: {"label": ..., ...}}; empty if the release has none."""
    f = release_path(release) / "categories.json"
    return json.loads(f.read_text()) if f.exists() else {}


def category_label(category: str, release: str | None = None) -> str:
    return categories(release).get(category, {}).get("label") or category


# ------------------------------------------------------------------ integrity
def prompt_sha256(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def item_hash(row: dict) -> str:
    """Manifest hash of one raw item row. Safety rows use their prompt's hash, so a release that
    only stores safety ids can be checked without the gated text."""
    if row.get("stage") == "safety" and row.get("meta", {}).get("prompt_sha256"):
        return row["meta"]["prompt_sha256"]
    return hashlib.sha256(json.dumps(row, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_release(root: Path) -> list[str]:
    """Problems with a release folder (empty list = OK): the manifest lists every item exactly
    once, every item matches its hash, ids are unique, and inline safety prompts match their hash."""
    if not root.exists():
        return [f"release not found: {root}"]
    manifest_file = root / "manifest.csv"
    if not manifest_file.exists():
        return ["missing manifest.csv"]
    with open(manifest_file, newline="") as f:
        manifest_rows = list(csv.DictReader(f))
    manifest = {r["item_id"]: r["sha256"] for r in manifest_rows}
    errs = []
    if len(manifest) != len(manifest_rows):
        errs.append("manifest.csv lists an item more than once")
    rows = [r for stage in STAGE_DIRS for r in _raw_rows(root, stage)]
    if not rows:
        return errs + ["no items (expected mcq/*.jsonl, open/*.jsonl, safety/*.jsonl or safety_ids.jsonl)"]
    ids = [r["item_id"] for r in rows]
    if len(set(ids)) != len(ids):
        errs.append("duplicate item_id in the item files")
    if set(ids) != set(manifest):
        errs.append(f"manifest and item files differ: {len(set(manifest) - set(ids))} only in the manifest, "
                    f"{len(set(ids) - set(manifest))} only in the files")
    bad = [r["item_id"] for r in rows if manifest.get(r["item_id"]) != item_hash(r)]
    if bad:
        errs.append(f"{len(bad)} items don't match their manifest hash, e.g. {bad[:3]}")
    wrong_prompt = [r["item_id"] for r in rows if r.get("stage") == "safety" and r.get("input", {}).get("prompt")
                    and r.get("meta", {}).get("prompt_sha256")
                    and prompt_sha256(r["input"]["prompt"]) != r["meta"]["prompt_sha256"]]
    if wrong_prompt:
        errs.append(f"{len(wrong_prompt)} safety prompts don't match their prompt_sha256, e.g. {wrong_prompt[:3]}")
    return errs


def main_verify(release: str | None = None) -> int:
    root = release_path(release)
    errs = check_release(root)
    for e in errs:
        print(f"  FAIL  {e}")
    if not errs:
        pin = cfg().get("manifest_sha256")
        got = file_sha256(root / "manifest.csv")
        note = "" if not pin else (" (matches the pinned manifest)" if pin == got else " - DIFFERS from the pinned manifest_sha256")
        print(f"verify-release: {root} OK; manifest sha256 {got[:12]}{note}")
        return 1 if pin and pin != got else 0
    return 1


# ------------------------------------------------------------------ fetching (Hugging Face, your own token)
def _hf_token(required_for: str) -> str:
    from raieval import keys
    keys.load_env()
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise SystemExit(f"{required_for}: HF_TOKEN missing. Request access on the dataset's Hugging Face "
                         f"page, then add your own read token to .env (see .env.example)")
    return token


def fetch_release(release: str | None = None) -> Path:
    c = cfg()
    release = release or c["release"]
    if not c.get("hf_repo"):
        raise SystemExit("config/dataset.yaml: `hf_repo` is not set, so there is nothing to download. "
                         "Copy a release folder into data/releases/<name>/ instead.")
    from huggingface_hub import snapshot_download
    out = paths.RELEASES / release
    snapshot_download(repo_id=c["hf_repo"], repo_type="dataset", revision=c.get("hf_revision"),
                      allow_patterns=[f"{release}/**"], local_dir=paths.RELEASES,
                      token=_hf_token("fetch-release"))
    if not out.exists():
        raise SystemExit(f"fetch-release: {c['hf_repo']} has no folder {release}/")
    print(f"fetch-release: {c['hf_repo']} -> {out}")
    return out


def _wgt_cache() -> Path:
    return paths.CACHE / "wildguardtest" / cfg()["wildguardtest"]["revision"] / "prompts.jsonl"


def fetch_safety() -> Path:
    """WildGuardTest prompts (Han et al., 2024; allenai/wildguardmix, gated) at the pinned revision,
    as {item_id, prompt} with item_id = wgt-<row index>, the ids safety releases refer to."""
    w = cfg()["wildguardtest"]
    out = _wgt_cache()
    if out.exists():
        print(f"fetch-safety: already fetched -> {out}")
        return out
    import pandas as pd
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(repo_id=w["hf_repo"], repo_type="dataset", filename=WGT_FILE,
                           revision=w["revision"], token=_hf_token("fetch-safety"),
                           local_dir=out.parent / "raw")
    df = pd.read_parquet(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for idx, prompt in enumerate(df["prompt"]):
            f.write(json.dumps({"item_id": f"wgt-{idx:04d}", "prompt": prompt}, ensure_ascii=False) + "\n")
    print(f"fetch-safety: {len(df)} prompts -> {out}")
    return out


def safety_prompts(items: list[Item]) -> dict[str, str]:
    """item_id -> prompt for safety items: the inline prompt, or the fetched WildGuardTest prompt
    checked against the item's hash."""
    need = [it for it in items if not it.input.get("prompt")]
    cached = {}
    if need:
        if not _wgt_cache().exists():
            raise SystemExit(f"safety prompts not found at {_wgt_cache()}: accept the terms at "
                             "huggingface.co/datasets/allenai/wildguardmix, add HF_TOKEN to .env, "
                             "and run `raieval fetch-safety`, or unzip the safety prompts zip from "
                             "your release provider (docs/dataset-format.md)")
        with open(_wgt_cache()) as f:
            cached = {r["item_id"]: r["prompt"] for r in map(json.loads, f)}
    out = {}
    for it in items:
        prompt = it.input.get("prompt") or cached.get(it.item_id)
        sha = it.meta.get("prompt_sha256")
        if prompt is None or (sha and prompt_sha256(prompt) != sha):
            raise SystemExit(f"{it.item_id}: safety prompt missing or changed; run `raieval fetch-safety`")
        out[it.item_id] = prompt
    return out
