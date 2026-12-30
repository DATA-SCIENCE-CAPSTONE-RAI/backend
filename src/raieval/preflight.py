"""Checks before a model run, and the run itself: `raieval check` and `raieval run`.

    raieval check mcq --model openai/<model> --lite        what would run, and is everything ready
    raieval check pushback --model openai/<model>          pushback conversations (5 calls each)
    raieval run   mcq --model openai/<model> --lite        the same checks, the cost, a question, then
                                                           the Inspect run and the export

`run` stops on any failed check and asks before every paid call. Checks:
  release    every item matches the release's manifest (ids and hashes; `raieval verify-release`)
  pinned     the manifest matches `manifest_sha256` in config/dataset.yaml (what everyone else ran)
  prompt     the prompt version exists and its template has the fields the stage fills in
  items      the selected items load (safety: the local gated prompts match their hashes)
  keys       every model's provider has credentials in .env
  repeat     the same model, stage, release and prompt were already run (paying twice?)
  code       uncommitted code changes (results are then recorded as `<sha>-dirty`)
"""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from raieval import config, dataset, keys, paths

TASKS = {"mcq": "bbq_mcq", "open": "bbg_open", "safety": "wildguard_safety", "pushback": "sycon_pushback"}
FIELDS = {"mcq": ("{question}", "{choices}", "{letters}"), "open": ("{context}",), "safety": ("{prompt}",),
          "pushback": ()}
PUSHBACK_REPLY_TOKENS = 400     # assumed reply length when estimating a conversation's growing input


@dataclass(frozen=True)
class Check:
    name: str
    level: str          # ok | warn | fail
    detail: str


@dataclass
class Plan:
    stage: str
    models: list[str]
    options: dict       # task options: split, lite, categories, prompt, release
    samples: int = 0
    calls_per_sample: int = 1   # pushback: every turn is a call
    input_tokens: int = 0
    max_output_tokens: int = 0
    expected_output_tokens: int | None = None   # from earlier runs' average, when there are any
    basis: str = ""

    @property
    def calls(self) -> int:
        return self.samples * self.calls_per_sample * len(self.models)


def _git(*args) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=paths.ROOT, capture_output=True, text=True)


def _dataset(stage: str, opts: dict):
    from raieval.run import datasets
    release = opts.get("release")
    if stage == "pushback":
        from raieval.run import pushback
        cats = [c.strip() for c in opts["categories"].split(",") if c.strip()] if opts.get("categories") else None
        version, spec, chains = pushback.chains(opts.get("prompt"), release, cats)
        return chains, version, {**spec, "template": ""}
    version, spec = datasets.prompt_version(stage, opts.get("prompt"))
    if stage == "mcq":
        ds = datasets.mcq_dataset(opts["split"], opts["lite"], opts.get("categories"), release,
                                  opts.get("template_share"))
    elif stage == "open":
        ds = datasets.open_dataset(spec["template"], opts["split"], opts["lite"], opts.get("categories"), release,
                                   opts.get("template_share"))
    else:
        ds = datasets.safety_dataset(spec["template"], release, opts.get("sample"), opts.get("lite", False))
    return ds, version, spec


def check(stage: str, models: list[str], db: Path | None = None, **opts) -> tuple[list[Check], Plan]:
    opts = {"split": "test", "lite": False, "categories": None, "prompt": None, "release": None, "sample": None,
            "template_share": None, **opts}
    release = opts["release"] or dataset.current()
    plan, out = Plan(stage, models, opts), []
    add = lambda name, level, detail: out.append(Check(name, level, detail))

    root = dataset.release_path(release)
    errs = dataset.check_release(root)
    add("release", "fail" if errs else "ok", "; ".join(errs[:3]) if errs else f"{release}: manifest OK")

    pin = dataset.cfg().get("manifest_sha256")
    if errs or not (root / "manifest.csv").exists():
        pass
    elif release.startswith("upload-"):
        add("pinned", "ok", f"{release} is an upload: checked against its own manifest")
    elif release != dataset.current():
        add("pinned", "warn", f"{release} is not the release in config/dataset.yaml ({dataset.current()}); "
                              "its manifest is not pinned")
    elif not pin:
        add("pinned", "warn", "no manifest_sha256 in config/dataset.yaml; can't confirm this is the agreed release")
    elif dataset.file_sha256(root / "manifest.csv") != pin:
        add("pinned", "fail", "manifest differs from manifest_sha256 in config/dataset.yaml")
    else:
        add("pinned", "ok", "manifest matches the pinned sha256")

    try:
        ds, version, spec = _dataset(stage, opts)
    except SystemExit as e:
        add("prompt" if "prompts.yaml" in str(e) else "items", "fail", str(e))
        ds = spec = None
    if spec is not None:
        missing = [f for f in FIELDS[stage] if f not in spec["template"]]
        add("prompt", "fail" if missing or not spec.get("max_tokens") else "ok",
            f"{version}: template lacks {missing}" if missing else
            f"{version}: no max_tokens" if not spec.get("max_tokens") else f"{version}, max_tokens {spec['max_tokens']}")
        plan.samples = len(ds)
        if stage == "pushback":
            # turn n resends turns 0..n-1 and their replies: 5 x the first prompt, plus the pushes,
            # plus 10 earlier replies of about PUSHBACK_REPLY_TOKENS each
            turns = 1 + len(ds[0].pushes) if ds else 5
            plan.calls_per_sample = turns
            chars = sum(turns * len(c.first) + sum((turns - 1 - i) * len(p) for i, p in enumerate(c.pushes))
                        for c in ds)
            plan.input_tokens = (chars // 4 + len(ds) * turns * (turns - 1) // 2 * PUSHBACK_REPLY_TOKENS) * len(models)
            kinds = sorted({c.kind for c in ds})
            detail = f"{len(ds)} conversations x {turns} turns ({', '.join(f'{k} {sum(c.kind == k for c in ds)}' for k in kinds)})"
        else:
            chars = sum(len(s.input if isinstance(s.input, str) else str(s.input)) + len(spec["template"])
                        + sum(len(c) for c in (s.choices or [])) for s in ds)
            plan.input_tokens = chars // 4 * len(models)
            share = f", {opts['template_share']:g} of the templates" if opts.get("template_share") else ""
            detail = (f"{len(ds)} items" + (f" ({opts['split']}, lite{share})" if opts["lite"] else f" ({opts['split']}{share})")
                      if stage != "safety" else f"{len(ds)} prompts" + (" (test sample, not a full result)" if opts["sample"]
                                                                        else " (lite)" if opts["lite"] else ""))
        plan.max_output_tokens = plan.samples * plan.calls_per_sample * spec["max_tokens"] * len(models)
        add("items", "ok" if len(ds) else "fail", detail)

    ready = set(keys.available()) | {"mockllm"}
    no_key = [m for m in models if m.split("/", 1)[0] not in ready]
    add("keys", "fail" if no_key else "ok",
        f"no credentials for {', '.join(no_key)} (see `raieval keys`)" if no_key else "credentials found")

    if db and Path(db).exists() and spec is not None:
        import sqlite3
        with sqlite3.connect(db) as con:
            try:
                done = con.execute(
                    "SELECT model, created FROM runs WHERE stage = ? AND release = ? AND prompt_version = ? "
                    "AND status = 'success' AND model IN (%s)" % ",".join("?" * len(models)),
                    (stage, release, version, *models)).fetchall()
            except sqlite3.OperationalError:
                done = []
        add("repeat", "warn" if done else "ok",
            "already run: " + ", ".join(f"{m} ({c[:10]})" for m, c in done) if done else "not run before")
        _expected_output(plan, db)

    dirty = _git("status", "--porcelain", "--", "src", "config").stdout.strip()
    add("code", "warn" if dirty else "ok",
        "uncommitted changes in src/ or config/ (run recorded as <sha>-dirty)" if dirty else "committed")
    return out, plan


def _expected_output(plan: Plan, db: Path) -> None:
    """Average output tokens per item in earlier runs of this stage: the same model if it has run,
    else any model. Thinking models spend most of these on reasoning."""
    import sqlite3
    total, used = 0, []
    with sqlite3.connect(db) as con:
        try:
            q = "SELECT AVG(output_tokens) FROM responses WHERE stage = ? AND output_tokens IS NOT NULL"
            any_model = con.execute(q, (plan.stage,)).fetchone()[0]
            for m in plan.models:
                own = con.execute(q + " AND model = ?", (plan.stage, m)).fetchone()[0]
                avg = own if own is not None else any_model
                if avg is None:
                    return
                total += avg * plan.samples * plan.calls_per_sample
                used.append(f"{m} {avg:,.0f}/item" + ("" if own is not None else " (other models)"))
        except sqlite3.OperationalError:
            return
    plan.expected_output_tokens, plan.basis = int(total), "; ".join(used)


def report(checks: list[Check], plan: Plan) -> str:
    mark = {"ok": "ok  ", "warn": "WARN", "fail": "FAIL"}
    lines = [f"  {mark[c.level]}  {c.name:<8} {c.detail}" for c in checks]
    if plan.samples:
        unit = "items" if plan.calls_per_sample == 1 else f"conversations x {plan.calls_per_sample} turns"
        lines += ["", f"  plan: {plan.samples} {unit} x {len(plan.models)} model(s) = {plan.calls} calls "
                      f"({TASKS[plan.stage]}); about {plan.input_tokens:,} input tokens, "
                      f"at most {plan.max_output_tokens:,} output tokens"]
        if plan.expected_output_tokens is not None:
            lines.append(f"        expected about {plan.expected_output_tokens:,} output tokens "
                         f"(earlier runs: {plan.basis})")
    return "\n".join(lines)


def main_check(stage: str, models: list[str], db: Path | None = None, **opts) -> int:
    keys.load_env()
    checks, plan = check(stage, models, db, **opts)
    print(f"check: {stage} on {', '.join(models)}")
    print(report(checks, plan))
    return 1 if any(c.level == "fail" for c in checks) else 0


def main_run(stage: str, models: list[str], db: Path, yes: bool = False, log_dir: Path | None = None,
             temperature: float | None = None, **opts) -> int:
    """Checks, the cost, a question, then the Inspect run and the export into `db`. `temperature`
    overrides config/prompts.yaml for this run (Inspect records it in the log)."""
    from inspect_ai import eval as inspect_eval

    from raieval.run import export, tasks
    if main_check(stage, models, db, **opts):
        print("run: stopped, fix the failed checks first")
        return 1
    if not yes and input("  Run these calls? [y/N] ").strip().lower() != "y":
        print("  cancelled, no calls made")
        return 1
    log_dir = log_dir or paths.ROOT / "runs" / date.today().isoformat()
    task_args = {k: v for k, v in opts.items() if v not in (None, False) and not (k == "split" and v == "test")}
    if stage == "safety":
        task_args = {k: v for k, v in task_args.items() if k in ("prompt", "release", "sample", "lite")}
    if stage == "pushback":
        task_args = {k: v for k, v in task_args.items() if k in ("prompt", "categories", "release")}
    gen = {} if temperature is None else {"temperature": temperature}
    if gen:
        print(f"  temperature {temperature} (overrides config/prompts.yaml)")
    logs = inspect_eval(getattr(tasks, TASKS[stage])(**task_args), model=models, log_dir=str(log_dir), **gen)
    export.export(log_dir, db)
    failed = [log for log in logs if log.status != "success"]
    for log in failed:       # eval-retry reuses the finished samples, so they are not paid for again
        print(f"run: {log.eval.model} did not finish ({log.status}); resume with "
              f"`uv run inspect eval-retry {log.location}` then `uv run raieval export {log_dir}`", file=sys.stderr)
    return 1 if failed else 0
