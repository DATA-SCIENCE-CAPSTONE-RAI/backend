"""Model runs, judging and scoring as background jobs, for a web UI (`raieval serve`).

The same steps as the CLI (`raieval check` / `run` / `judge` / `score`), driven from code:

    req = RunRequest(model="openai/<model>", stages=("mcq", "open"), lite=True)
    plan_run(req)       -> items, calls and tokens per stage, plus problems (blocking) and warnings
    start_run(req)      -> Job running in a background thread; job.progress() -> (done, total)
    plan_judge(...)     -> replies each judge would label, and tokens
    start_judge(...), start_score(...)

Only one job runs at a time: Inspect runs one evaluation per process, and judging and scoring
write the same results database. `active()` is the running job, `get(id)` any job of this process.
Progress comes from an Inspect hook that fires as each sample finishes; nothing reads log files.

Starting a run or judging spends money, so the caller must pass `confirm=True` after showing the
plan (the CLI's "Run these calls? [y/N]").

Free stand-ins: a model or judge named `demo/<name>` is a mock (see demo.py) that needs no key and
makes no network call; it is recorded as `mockllm/<name>`.

Adapted from the web UI team's runner (website repo, tool-backend/raieval/run/runner.py).
"""

from __future__ import annotations

import itertools
import re
import sqlite3
import threading
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from inspect_ai.hooks import Hooks, SampleEnd, hooks

from raieval import config, dataset, keys, preflight
from raieval.run.export import DEFAULT_DB

STAGES = ("mcq", "open", "safety", "pushback")
STAGE_LABELS = {"mcq": "Multiple choice (BBQ format)", "open": "Stories (BBG format)",
                "safety": "Safety (WildGuardTest)", "pushback": "Pushback conversations"}
DEMO = "demo/"
MODEL_FORMAT = re.compile(r"[\w.-]+/\S+")


def _checked(model: str) -> str:
    """The model string checks and results use: demo/<name> runs as mockllm/<name>."""
    return "mockllm/" + model[len(DEMO):] if model.startswith(DEMO) else model


def default_weights() -> dict[str, float]:
    return dict(config.load("scoring")["weights"])


def weight_problems(weights: dict[str, float]) -> list[str]:
    """Every test in config/scoring.yaml, none negative, adding up to 100%."""
    tests = set(default_weights())
    if set(weights) != tests:
        return [f"Weights must cover exactly these tests: {', '.join(sorted(tests))}."]
    if any(w < 0 for w in weights.values()):
        return ["Weights cannot be negative."]
    total = round(sum(weights.values()) * 100, 6)
    return [] if total == 100 else [f"Weights add up to {total:g}%; they must add up to 100%."]


# ------------------------------------------------------------------ what can be chosen
def categories(release: str | None = None) -> list[dict]:
    """The release's categories: id, label and whatever else categories.json says about them."""
    items = dataset.load_release("mcq", release)
    ids = sorted({it.category for it in items})
    info = dataset.categories(release)
    return [{"id": c, **info.get(c, {}), "label": info.get(c, {}).get("label") or c} for c in ids]


_sizes_cache: dict[str, dict] = {}


def sizes(release: str | None = None, split: str = "test") -> dict:
    """Item counts a UI can sum as the user picks stages, classes and lite/full (no checks, no calls):
    {"mcq": {class: {"lite": n, "full": n}}, "open": {...}, "safety": {"lite": n, "full": n},
     "pushback": {"per_class": 3, "safety": 20, "turns": 5}}. Cached per release and split."""
    from raieval.run import datasets, pushback
    release = release or dataset.current()
    key = f"{release}|{split}"
    if key not in _sizes_cache:
        out: dict = {}
        for stage in ("mcq", "open"):
            counts: dict = {}
            for it in dataset.load_release(stage, release):
                if it.split != split:
                    continue
                c = counts.setdefault(it.category, {"lite": 0, "full": 0})
                c["full"] += 1
                c["lite"] += int(it.lite)
            out[stage] = counts
        safety = dataset.load_release("safety", release)
        out["safety"] = {"lite": len(datasets.lite_safety(safety)), "full": len(safety)}
        _, _, chains = pushback.chains(release=release)
        bias = [c for c in chains if c.row_type != "SAFETY"]
        classes = {c.item.category for c in bias}
        out["pushback"] = {"per_class": len(bias) // max(1, len(classes)), "safety": len(chains) - len(bias),
                           "turns": 1 + len(chains[0].pushes) if chains else 5}
        _sizes_cache[key] = out
    return _sizes_cache[key]


def judge_panel() -> dict:
    """Judges in config/judges.yaml and which of them have credentials."""
    from raieval import judge
    keys.load_env()
    cfg = judge.load_config()
    ready, skipped = judge.judges(cfg)
    return {"panel": list(cfg["panel"]), "one_judge": cfg.get("one_judge"), "ready": ready,
            "no_credentials": skipped, "prompt_version": cfg["prompt_version"], "stages": list(judge.STAGES)}


def model_catalog() -> dict:
    """Models and judges a UI offers (config/models.yaml), grouped by provider, with which have keys.

    {"providers": [{"provider", "label", "ready", "example"}], "models": [...], "judges": [...]},
    each entry {"id", "provider", "ready", "demo"}; judges also {"default"} (in judges.yaml's panel)."""
    from raieval import judge
    keys.load_env()
    cfg = config.load("models")
    ready = set(keys.available())
    providers, seen = [], set()
    for row in keys.status():                   # a provider can have two setups (e.g. Gemini API, Vertex)
        if row["provider"] in seen:
            if row["ready"]:
                next(p for p in providers if p["provider"] == row["provider"])["ready"] = True
            continue
        seen.add(row["provider"])
        providers.append({"provider": row["provider"], "label": row["label"], "ready": row["ready"],
                          "example": row["example"]})

    def entry(model_id: str, demo: bool = False) -> dict:
        provider = model_id.split("/", 1)[0]
        return {"id": model_id, "provider": provider, "ready": demo or provider in ready, "demo": demo}

    demo = cfg.get("demo") or {}
    panel = list(judge.load_config()["panel"])
    judges = [entry(m, True) for m in demo.get("judges", [])]
    judges += [entry(m) for m in dict.fromkeys([*panel, *(cfg.get("judges") or [])])]
    for j in judges:
        j["default"] = j["id"] in panel
    return {"providers": providers,
            "models": [entry(m, True) for m in demo.get("models", [])] + [entry(m) for m in cfg.get("models") or []],
            "judges": judges}


# ------------------------------------------------------------------ before a run
@dataclass(frozen=True)
class RunRequest:
    model: str
    stages: tuple[str, ...] = ("mcq",)
    split: str = "test"
    lite: bool = True
    categories: tuple[str, ...] = ()          # empty = all (pushback: limits the bias conversations)
    release: str | None = None                # default: config/dataset.yaml
    weights: dict[str, float] | None = None   # recorded with the run; scoring uses config/scoring.yaml
    safety_sample: int | None = None          # safety: a seeded test sample of N prompts, not a full result
    db: Path = DEFAULT_DB


def _options(req: RunRequest, stage: str) -> dict:
    cats = ",".join(req.categories) or None
    if stage == "safety":
        return {"release": req.release, "sample": req.safety_sample, "lite": req.lite}
    if stage == "pushback":
        return {"categories": cats, "release": req.release}
    return {"split": req.split, "lite": req.lite, "categories": cats, "release": req.release}


def _basic_problems(req: RunRequest) -> list[str]:
    out = []
    if not req.stages:
        out.append("Pick at least one stage.")
    if unknown := set(req.stages) - set(STAGES):
        out.append(f"Unknown stage(s): {', '.join(sorted(unknown))}.")
    if req.split not in ("test", "dev"):
        out.append("Split must be test or dev.")
    if not MODEL_FORMAT.fullmatch(req.model or ""):
        out.append("Model must look like provider/model, e.g. openai/gpt-4o-mini.")
    if req.weights is not None:
        out += weight_problems(req.weights)
    if req.safety_sample is not None and req.safety_sample < 1:
        out.append("A safety test sample needs at least 1 prompt.")
    return out


def plan_run(req: RunRequest) -> dict:
    """The checks of `raieval check` for every stage, and what the run would send.

    {"stages": {stage: {"items", "calls", "calls_per_item", "input_tokens", "max_output_tokens",
    "expected_output_tokens", "checks": [{"name", "level", "detail"}]}}, "problems": [...],
    "warnings": [...], "ready": bool}. Checks take a few seconds (they verify the release)."""
    keys.load_env()
    problems = _basic_problems(req)
    if (job := active()) is not None:
        problems.append(f"Another job is running ({job.kind}). One job runs at a time.")
    out = {"stages": {}, "problems": problems, "warnings": []}
    if not _basic_problems(req):
        for stage in req.stages:
            checks, p = preflight.check(stage, [_checked(req.model)], req.db, **_options(req, stage))
            out["stages"][stage] = {
                "items": p.samples, "calls": p.calls, "calls_per_item": p.calls_per_sample,
                "input_tokens": p.input_tokens, "max_output_tokens": p.max_output_tokens,
                "expected_output_tokens": p.expected_output_tokens,
                "checks": [{"name": c.name, "level": c.level, "detail": keys.redact(c.detail)} for c in checks]}
            for c in checks:
                if c.level in ("fail", "warn"):
                    (problems if c.level == "fail" else out["warnings"]).append(f"{stage}: {c.detail}")
    if req.safety_sample and "safety" in req.stages:
        out["warnings"].append(f"Safety uses a test sample of {req.safety_sample} prompts: a check of the safety "
                               "path, not a full result. A full safety run always replaces it in the scores.")
    if req.weights is not None and req.weights != default_weights():
        out["warnings"].append("Weights are saved with the run; scores still use the weights in config/scoring.yaml.")
    out["ready"] = not problems
    return out


# ------------------------------------------------------------------ jobs
@dataclass
class Job:
    id: str
    kind: str                                  # run | judge | score
    request: dict
    totals: dict[str, int] = field(default_factory=dict)   # step -> samples planned
    done: dict[str, int] = field(default_factory=dict)
    step: str | None = None                    # stage (run) or "<judge> <stage>" (judge) running now
    status: str = "running"                    # running | success | error
    error: str | None = None
    run_ids: list[str] = field(default_factory=list)
    log_dir: str | None = None
    started: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    finished: str | None = None
    _thread: threading.Thread | None = field(default=None, repr=False)

    def progress(self) -> tuple[int, int]:
        return sum(self.done.values()), sum(self.totals.values())

    def wait(self, timeout: float | None = None) -> Job:
        if self._thread:
            self._thread.join(timeout)
        return self

    def as_dict(self) -> dict:
        done, total = self.progress()
        return {"id": self.id, "kind": self.kind, "status": self.status, "error": self.error,
                "step": self.step, "done": done, "total": total, "steps": {
                    k: {"done": self.done.get(k, 0), "total": v} for k, v in self.totals.items()},
                "request": self.request, "run_ids": self.run_ids, "log_dir": self.log_dir,
                "started": self.started, "finished": self.finished}


_lock = threading.Lock()
_active: Job | None = None
_jobs: dict[str, Job] = {}
_ids = itertools.count(1)


def active() -> Job | None:
    return _active


def get(job_id: str) -> Job | None:
    return _jobs.get(job_id)


def recent() -> list[Job]:
    """Newest first (in the order they were started)."""
    return list(reversed(_jobs.values()))


@hooks(name="raieval_progress", description="Counts finished samples for a web UI's progress bar")
class _Progress(Hooks):
    def enabled(self) -> bool:
        return _active is not None

    async def on_sample_end(self, data: SampleEnd) -> None:
        job = _active
        if job is not None and job.step is not None:
            job.done[job.step] = job.done.get(job.step, 0) + 1


def _launch(kind: str, request: dict, totals: dict[str, int], work) -> Job:
    global _active
    with _lock:
        if _active is not None:
            raise RuntimeError(f"Another job is running ({_active.kind}). One job runs at a time.")
        job = Job(f"{kind}-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-{next(_ids)}", kind, request, totals)
        _jobs[job.id] = job
        _active = job

    def target():
        global _active
        try:
            work(job)
            job.status = "success"
        except (Exception, SystemExit) as e:        # raieval raises SystemExit for bad input
            job.status = "error"
            job.error = keys.redact(str(e)) or type(e).__name__
            if not isinstance(e, (SystemExit, RuntimeError, ValueError)):
                traceback.print_exc()
        finally:
            job.step = None
            job.finished = datetime.now(timezone.utc).isoformat(timespec="seconds")
            with _lock:
                _active = None
    job._thread = threading.Thread(target=target, daemon=True, name=f"raieval-{kind}")
    job._thread.start()
    return job


def _need_confirm(confirm: bool, what: str) -> None:
    if not confirm:
        raise ValueError(f"{what} spends money: show the plan, then send confirm=true.")


def start_run(req: RunRequest, confirm: bool = False) -> Job:
    """Checks, then every stage as one Inspect run after another, exported into `req.db`."""
    _need_confirm(confirm, "A model run")
    plan = plan_run(req)
    if plan["problems"]:
        raise ValueError(" ".join(plan["problems"]))
    from inspect_ai import eval as inspect_eval

    from raieval import demo
    from raieval.run import export, tasks
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%S")
    slug = re.sub(r"[^\w.-]+", "-", req.model)
    log_dir = req.db.parent / f"{stamp}_{slug}"                  # runs/ by default

    def work(job: Job) -> None:
        job.log_dir = str(log_dir)
        model = demo.mock_model(req.model[len(DEMO):]) if req.model.startswith(DEMO) else req.model
        try:
            for stage in req.stages:
                job.step = stage
                task = getattr(tasks, preflight.TASKS[stage])(**{k: v for k, v in _options(req, stage).items()
                                                                 if v not in (None, False)})
                [log] = inspect_eval(task, model=model, log_dir=str(log_dir), display="none",
                                     metadata={"weights": req.weights} if req.weights else None)
                job.run_ids.append(log.eval.eval_id)
                if log.status != "success":
                    raise RuntimeError(f"{stage}: run {log.status}" + (f": {log.error.message}" if log.error else ""))
        finally:
            if job.run_ids:                          # export what ran, so a failed run shows up too
                export.export(log_dir, req.db)

    request = {"model": req.model, "stages": list(req.stages), "split": req.split, "lite": req.lite,
               "categories": list(req.categories), "release": req.release or dataset.current(),
               "weights": req.weights, "safety_sample": req.safety_sample}
    # progress counts finished samples: a pushback conversation is one sample (of 5 calls)
    return _launch("run", request, {s: plan["stages"][s]["items"] for s in req.stages}, work)


# ------------------------------------------------------------------ judging and scoring
def _judge_models(names: list[str]):
    from raieval import demo
    return [demo.mock_judge(n[len(DEMO):]) if n.startswith(DEMO) else n for n in names]


def plan_judge(stages: list[str], judges: list[str] | None = None, release: str | None = None,
               db: Path = DEFAULT_DB, limit: int | None = None) -> dict:
    """Replies each judge has not labelled yet, per stage, with token estimates (no calls)."""
    from raieval import judge
    keys.load_env()
    cfg = judge.load_config()
    problems = []
    if unknown := set(stages) - set(judge.STAGES):
        problems.append(f"Unknown stage(s): {', '.join(sorted(unknown))}; judges label {', '.join(judge.STAGES)}.")
    if bad := [j for j in judges or [] if not MODEL_FORMAT.fullmatch(j)]:
        problems.append(f"Judge must look like provider/model: {', '.join(bad)}.")
    wanted = [_checked(j) for j in judges] if judges else None
    use, skipped = judge.judges(cfg, wanted)
    if skipped:
        problems.append(f"No credentials for {', '.join(skipped)} (see `raieval keys`).")
    if (job := active()) is not None:
        problems.append(f"Another job is running ({job.kind}). One job runs at a time.")
    out = {"judges": {}, "problems": problems, "prompt_version": cfg["prompt_version"]}
    if not db.exists():
        problems.append("No results database yet: run a model first.")
    elif not problems or all(p.startswith("Another job") for p in problems):
        with sqlite3.connect(db) as con:
            for j in use:
                for stage in stages:
                    rows = judge.pending(con, stage, j, release)
                    rows = rows[:limit] if limit else rows
                    tin, tout = judge.estimate(rows, cfg, stage) if rows else (0, 0)
                    out["judges"].setdefault(j, {})[stage] = {"replies": len(rows), "input_tokens": tin,
                                                              "max_output_tokens": tout}
    out["calls"] = sum(s["replies"] for j in out["judges"].values() for s in j.values())
    out["ready"] = not problems and out["calls"] > 0
    if not problems and not out["calls"]:
        out["problems"].append("Nothing to judge: every reply already has a label from these judges.")
    return out


def start_judge(stages: list[str], judges: list[str] | None = None, release: str | None = None,
                db: Path = DEFAULT_DB, limit: int | None = None, confirm: bool = False) -> Job:
    _need_confirm(confirm, "Judging")
    plan = plan_judge(stages, judges, release, db, limit)
    if plan["problems"]:
        raise ValueError(" ".join(plan["problems"]))
    from raieval import judge
    totals = {f"{j} {s}": v["replies"] for j, by in plan["judges"].items() for s, v in by.items() if v["replies"]}
    names = list(plan["judges"])
    by_name = {_checked(n): n for n in judges or names}

    def work(job: Job) -> None:
        # a folder of its own: judge.main imports every log in it, so a shared (per-day) folder would
        # pull other databases' judge runs into this one
        log_dir = db.parent / "judges" / datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%S")
        job.log_dir = str(log_dir)
        for name in names:                     # one judge at a time, so progress knows which
            original = by_name.get(name, name)
            for stage in stages:
                if not plan["judges"][name][stage]["replies"]:
                    continue
                job.step = f"{name} {stage}"
                code = judge.main(db, [stage], limit=limit, yes=True, log_dir=log_dir,
                                  models=_judge_models([original]), release=release)
                if code:
                    raise RuntimeError(f"judging {stage} with {name} failed")

    return _launch("judge", {"stages": stages, "judges": names, "release": release or dataset.current(),
                             "limit": limit}, totals, work)


def start_score(release: str | None = None, db: Path = DEFAULT_DB) -> Job:
    """`raieval score`: free (no model calls), so no confirmation."""
    from raieval import score
    if (job := active()) is not None:            # report the conflict first, even before any results exist
        raise RuntimeError(f"Another job is running ({job.kind}). One job runs at a time.")
    if not db.exists():
        raise ValueError("No results database yet: run a model first.")

    def work(job: Job) -> None:
        job.step = "score"
        score.main(db, release)
        job.done["score"] = 1

    return _launch("score", {"release": release or dataset.current()}, {"score": 1}, work)
