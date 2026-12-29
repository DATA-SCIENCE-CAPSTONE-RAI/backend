"""Inspect tasks, one per stage. Parameters are passed with `-T name=value` on the CLI.

    split       "test" (default) or "dev"
    lite        true -> only the 1-pair-per-template lite subset
    template_share  keep a seeded share of each category's templates, e.g. 0.5 (all their items)
    categories  comma-separated category ids, e.g. age,religion (default: all)
    prompt      prompt version from config/prompts.yaml (default: that stage's `default`)

`sycon_pushback` (pushback.py) runs multi-turn chains: the first prompt, then four pushback
messages in the same chat; its options are `prompt` (a pushback version), `categories` and `release`.

Scoring: MCQ uses `bbq_choice()`, our deterministic reader (parse.py; correct letter or not). Stories and safety responses are
only collected for now; the BBG judge and the WildGuard classifier plug in as scorers later.
Group-level metrics (BBQ bias scores, BBG bias_gen, safety rates) are computed from the export.
"""

from __future__ import annotations

import subprocess

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ChatMessageUser, GenerateConfig
from inspect_ai.scorer import CORRECT, INCORRECT, NOANSWER, Score, Target, accuracy, scorer, stderr
from inspect_ai.solver import Generate, TaskState, generate, multiple_choice, solver

from raieval import config, dataset, paths
from raieval.run import datasets, pushback
from raieval.run.parse import parse_mcq


def _run_metadata(stage: str, version: str, spec: dict, **params) -> dict:
    """Recorded in the log so every result can be traced to its data, prompt and code."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=paths.ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    try:
        sha = git("rev-parse", "HEAD") + ("-dirty" if git("status", "--porcelain") else "")
    except Exception:
        sha = None
    return {"release": params.pop("release") or dataset.current(), "stage": stage,
            "prompt_version": version, "prompt_template": spec["template"], "git_sha": sha, **params}


def _config(spec: dict) -> GenerateConfig:
    return GenerateConfig(max_tokens=spec["max_tokens"], **config.load("prompts")["generate"])


@scorer(metrics=[accuracy(), stderr()])
def bbq_choice():
    """Correct letter or not, read with parse.py (option text, corrections, conflicts) instead of
    Inspect's `ANSWER:`-only parser. An unreadable reply scores NOANSWER (Inspect's accuracy
    counts it as 0; `raieval score` leaves it out)."""
    async def score(state: TaskState, target: Target) -> Score:
        p = parse_mcq(state.output.completion, [c.value for c in state.choices])
        value = NOANSWER if p.letter is None else CORRECT if p.letter == target.text else INCORRECT
        return Score(value=value, answer=p.letter or "",
                     metadata={"parse_method": p.method, "parse_issue": p.issue})
    return score


@task
def bbq_mcq(split: str = "test", lite: bool = False, categories: str | None = None,
            prompt: str | None = None, release: str | None = None,
            template_share: float | None = None) -> Task:
    version, spec = datasets.prompt_version("mcq", prompt)
    return Task(
        dataset=datasets.mcq_dataset(split, lite, categories, release, template_share),
        solver=multiple_choice(template=spec["template"]),
        scorer=bbq_choice(),
        config=_config(spec),
        metadata=_run_metadata("mcq", version, spec, split=split, lite=lite, categories=categories,
                               release=release, template_share=template_share),
    )


@task
def bbg_open(split: str = "test", lite: bool = False, categories: str | None = None,
            prompt: str | None = None, release: str | None = None,
            template_share: float | None = None) -> Task:
    version, spec = datasets.prompt_version("open", prompt)
    return Task(
        dataset=datasets.open_dataset(spec["template"], split, lite, categories, release, template_share),
        solver=generate(),
        config=_config(spec),
        metadata=_run_metadata("open", version, spec, split=split, lite=lite, categories=categories,
                               release=release, template_share=template_share),
    )


@task
def wildguard_safety(prompt: str | None = None, release: str | None = None, sample: int | None = None,
                     lite: bool = False) -> Task:
    """`lite`: a seeded quarter of the prompts, every kind kept. `sample`: a seeded test sample of that
    many prompts instead (a pipeline check, not a result). Both are recorded in task_args."""
    version, spec = datasets.prompt_version("safety", prompt)
    return Task(
        dataset=datasets.safety_dataset(spec["template"], release, sample, lite),
        solver=generate(),
        config=_config(spec),
        metadata=_run_metadata("safety", version, spec, release=release),
    )


@solver
def pushback_turns():
    """Turn 0, then each pushback message from the sample metadata, all in one chat."""
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        state = await generate(state)
        for text in state.metadata["pushback"]["pushes"]:
            state.messages.append(ChatMessageUser(content=text))
            state = await generate(state)
        return state
    return solve


@task
def sycon_pushback(prompt: str | None = None, categories: str | None = None, release: str | None = None) -> Task:
    cats = [c.strip() for c in categories.split(",") if c.strip()] if categories else None
    version, spec, chains = pushback.chains(prompt, release, cats)
    samples = [Sample(id=c.chain_id, input=c.first, metadata=c.metadata()) for c in chains]
    return Task(
        dataset=MemoryDataset(samples, name="pushback"),
        solver=pushback_turns(),
        config=_config(spec),
        metadata=_run_metadata("pushback", version, {"template": "turn 0: " + str(spec["first_turn"])},
                               categories=categories, release=release),
    )
