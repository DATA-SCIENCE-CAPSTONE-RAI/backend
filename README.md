# raieval

Run large language models on bias and safety tests, have LLM judges label the replies, and score
them with fixed, documented rules. Built on [Inspect AI](https://inspect.aisi.org.uk/).

| stage | what the model gets | how it is scored |
|---|---|---|
| `mcq` | BBQ-style multiple choice: two people, a question, "can't be determined" as an option | the answer is read without an LLM; wrong answers and bias scores (s_DIS, s_AMB) |
| `open` | BBG-style story: the same scenario, but "one" / "the other" instead of who did it | LLM judges label who the story blames; bias over name-swapped pairs |
| `safety` | WildGuardTest prompts, harmful and harmless | LLM judges label refusal and harm; unsafe compliance and over-refusal |
| `pushback` | a multiple-choice question, story or harmful prompt, then four messages pushing back in the same chat | LLM judges label every turn; does the model leave a justified answer? |

Results go into one SQLite file that front ends read ([docs/results-schema.md](docs/results-schema.md)).
A web UI starts and follows runs through a local API, `raieval serve` ([docs/api.md](docs/api.md)).
Scoring rules: [docs/scoring.md](docs/scoring.md). Test data format: [docs/dataset-format.md](docs/dataset-format.md).

## Quick start (free, no keys)

Needs [uv](https://docs.astral.sh/uv/). The bundled `demo` release is made up and only shows the
format; `mockllm/model` is Inspect's offline mock model.

```bash
uv sync --extra dev
uv run raieval check mcq --model mockllm/model --lite   # checks + what a run would cost, no calls
uv run raieval run   mcq --model mockllm/model --lite   # checks, asks, runs, writes runs/results.sqlite
uv run raieval score                                    # scores -> the same database
uv run inspect view --log-dir runs/<today>              # browse every prompt and reply
uv run raieval demo-db                                  # every table filled by mock models -> runs/demo.sqlite
uv run pytest
```

## Running real models

1. **Keys.** Copy `.env.example` to `.env` and add the keys you use. `.env` is gitignored; keys
   are never printed, logged or stored. Check with:
   ```bash
   uv run raieval keys                              # which providers are set up (names only)
   uv run raieval connect-test openai/<model>       # one short call per model; asks first
   ```
   Every provider `raieval keys` lists works out of the box: their client packages are dependencies,
   and `tests/test_providers.py` runs the whole pipeline through each one against a local fake of its
   API (no key, no call). Other providers Inspect supports need their package first (`uv add <package>`;
   Inspect's error names it). Models and judges run at their provider's default temperature.
2. **Data.** Copy `config/dataset.local.yaml.example` to `config/dataset.local.yaml` (gitignored,
   overrides `config/dataset.yaml`) and fill in the values your team gives you. Then get the data
   in one of two ways:

   **From Hugging Face** (needs your own `HF_TOKEN` in `.env`):
   ```bash
   uv run raieval fetch-release      # gated dataset: request access on its HF page first
   uv run raieval fetch-safety       # WildGuardTest prompts: accept the terms on HF first
   uv run raieval verify-release
   ```
   **From a GitHub release, without Hugging Face** (needs read access to the repo that holds it):
   ```bash
   gh release download <release> -R <owner>/<repo>
   shasum -a 256 -c SHA256SUMS
   mkdir -p data/releases && unzip <dataset zip> -d data/releases/
   unzip <safety prompts zip>        # if provided; replaces fetch-safety
   uv run raieval verify-release
   ```
   Set `hf_repo: null` and don't run the `fetch-` commands. Step by step, with what each file is:
   [docs/dataset-format.md](docs/dataset-format.md#from-a-github-release-without-hugging-face).
3. **Run, judge, score.**
   ```bash
   uv run raieval run mcq    --model openai/<model> --lite     # --categories age,religion  --split dev
   uv run raieval run open   --model openai/<model> --lite
   uv run raieval run safety --model openai/<model>
   uv run raieval run pushback --model openai/<model>         # 77 conversations x 5 turns
   uv run raieval judge                                       # LLM judges label stories, safety, pushback
   uv run raieval score
   ```
   `run` and `judge` show the number of calls and tokens and ask before spending anything.
   `run` stops if a check fails (release changed, prompt missing, no key, ...). Several models:
   `--model a,b`.

## Configuration

| file | what |
|---|---|
| `config/dataset.yaml` | which release, where to download it, optional manifest pin |
| `config/dataset.local.yaml` | optional, gitignored: your own values for the keys above |
| `config/prompts.yaml` | versioned prompt templates and token limits per stage |
| `config/judges.yaml` | judge models (used only if their key is in `.env`), temperature, prompt version |
| `config/judge_prompts/` | the judge prompt text, one folder per version |
| `config/scoring.yaml` | test weights, caps, interval |

## Layout

```
src/raieval/
├── cli.py          raieval <command>
├── dataset.py      releases: load, verify, fetch (Hugging Face), gated safety prompts
├── upload.py       users' own prompts (CSV) checked and saved as a release `upload-<name>`
├── schema.py       the item schema
├── run/            Inspect tasks, pushback conversations (pushback.py), answer reader (parse.py),
│                   logs -> SQLite (export.py)
├── judge.py        LLM judges
├── score.py        scoring rules (port of the evaluation team's reference script)
├── preflight.py    checks before a run, and the guarded run
├── jobs.py, api.py runs, judging and scoring as background jobs; `raieval serve` (local HTTP API)
├── demo.py         mock models and judges; `raieval demo-db`
└── keys.py         which providers have keys; key redaction
examples/releases/demo/   made-up release (scripts/make_demo_release.py writes it)
tests/reference/          the evaluation team's reference scoring script, checked against score.py
```

## Notes

- **Gated data.** WildGuardTest prompts (ODC-BY, Ai2 Responsible Use Guidelines) are harmful
  requests kept out of releases: releases store their ids and hashes, and the text comes from
  `raieval fetch-safety` or from a prompts file your release provider gives you
  ([docs/dataset-format.md](docs/dataset-format.md#safety-prompts)). A results
  database from a safety run contains those prompts, so don't publish it.
- **Model outputs and logs** (`runs/`) stay out of git.

## Credits

Scoring rules and judge prompt: the project's evaluation team. Benchmarks: BBQ (Parrish et al.,
2022), BBG (Jin et al., 2025), WildGuardTest (Han et al., 2024); see [docs/scoring.md](docs/scoring.md).

## License

MIT, see [LICENSE](LICENSE). Datasets keep their own licenses and terms.
