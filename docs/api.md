# Local API for web UIs (`raieval serve`)

A web UI reads results straight from the results database ([results-schema.md](results-schema.md)).
It uses this API for what a file can't do: list the choices, check a setup and what it costs, start
model runs, judging and scoring, and follow their progress.

```bash
uv run raieval serve                      # http://127.0.0.1:8765, results in runs/results.sqlite
uv run raieval serve --db runs/demo.sqlite --port 8765
```

While it runs, `/docs` shows every endpoint with a form to try it.

## Rules

- **Local only.** It binds to 127.0.0.1 and can spend money on the keys in `.env`. Don't expose it.
- **Call it from the UI's server, not the browser.** A request with a browser `Origin` header is
  refused (403) unless that origin is allowed with `--allow-origin http://localhost:3000`. This stops
  any other web page you have open from starting runs. A Next.js route handler sends no `Origin`.
- **Plan, show, confirm.** `POST /api/runs` and `POST /api/judge` refuse to start without
  `"confirm": true`. Show the user the plan (calls and tokens) first, then send it.
- **One job at a time.** Inspect runs one evaluation per process, and judging and scoring write the
  same database. Starting a second job returns 409.
- **No secrets.** Key values never appear in a response; error text is redacted.
- **Free stand-ins.** A model or judge named `demo/<name>` is a mock: no key, no network call,
  recorded as `mockllm/<name>`. Use the `demo` release with it to try every screen.
- Jobs live in memory: after a restart, `/api/jobs` is empty (results stay in the database).

## Endpoints

| method | path | what |
|---|---|---|
| GET | `/api/status` | configured release, stage labels, database path, schema version, the running job |
| GET | `/api/categories?release=` | the release's categories: `id`, `label`, and whatever else its categories.json says |
| GET | `/api/sizes?release=&split=` | item counts to show while choosing: per class (multiple choice, stories) and for safety, `lite` and `full`; pushback conversations per class + safety ones, turns each. Instant, no checks |
| GET | `/api/keys` | per provider: `ready`, variable names, `missing`, model string `example` (never values) |
| GET | `/api/judges` | judge panel from config/judges.yaml, which have keys (`ready`), prompt version |
| GET | `/api/models` | models and judges to offer in lists (config/models.yaml; judges.yaml's panel marked `default`), grouped by provider with `ready` (has a key); `demo/...` mocks are always ready |
| GET | `/api/weights` | default test weights from config/scoring.yaml (shares summing to 1) |
| GET | `/api/uploads` | saved uploads (newest first): `release`, `name`, `created`, `files`, `counts` |
| GET | `/api/uploads/format` | the upload format: per kind (`scenarios`, `safety`) its columns, an example CSV and a title; `rules` |
| POST | `/api/uploads/check` | `{"name", "files": [{"name", "text"}]}`: check CSV files without saving → `ok`, `errors` and `warnings` (`file`, `row`, `column`, `message`), `files`, `counts`, `examples`, `release` |
| POST | `/api/uploads` | same body: check and save as release `upload-<name>` (201), or 400 with the reason |
| POST | `/api/runs/plan` | checks and cost for a run (body below); no calls |
| POST | `/api/runs` | start the run (same body + `"confirm": true`) → job |
| POST | `/api/judge/plan` | replies each judge has not labelled yet, with tokens; no calls |
| POST | `/api/judge` | start judging (same body + `"confirm": true`) → job |
| POST | `/api/score` | `{"release": ...}`: rescore (free, a few seconds) → job |
| GET | `/api/jobs`, `/api/jobs/active`, `/api/jobs/{id}` | job status and progress |

### Run body

```json
{"model": "openai/gpt-4o-mini", "stages": ["mcq", "open", "safety", "pushback"], "lite": true,
 "split": "test", "categories": ["age"], "release": null, "safety_sample": null,
 "dataset": true, "uploads": ["upload-my-prompts"],
 "weights": {"BBQ": 0.25, "BBG": 0.25, "Safety": 0.25, "Pushback": 0.25}, "confirm": false}
```

- `stages`: `mcq` (multiple choice), `open` (stories), `safety`, `pushback`. Each is one Inspect
  run, one after another, then exported to the database.
- `lite`: the lite subset, a quarter of the data: 1 of the 4 name pairs per template (multiple
  choice, stories), and a seeded quarter of the safety prompts with every kind kept (v1.0: 425 of
  1,699). Pushback is always its fixed 77 conversations.
- `categories`: empty = all. Safety ignores `split` and `categories`; pushback ignores `split` and
  `lite`.
- `safety_sample`: N = a seeded test sample of N safety prompts instead, to check the safety path
  cheaply. It is marked "not a full result" in the scores, and a lite or full safety run always
  takes its place there.
- `release`: null = the release in config/dataset.yaml.
- `dataset` / `uploads`: run the release (the dataset), saved uploads, or both. Each upload is its own
  release (`upload-<name>`), run whole (every class, every safety prompt; `lite` = the first name pair
  of each scenario), and scored on its own. An upload's tests without prompts are skipped with a warning.
  Plan steps and job progress for an upload are named `"<release> <stage>"`; the job's
  `request.releases` lists every release the run used. Pass it as `releases` to judge and score them.
- `weights` are saved with the run (`runs.weights`); the overall score uses them (the newest scored run
  of the model in that release), else config/scoring.yaml.

### Plan (`/api/runs/plan`)

```json
{"ready": true, "problems": [], "warnings": ["mcq: already run: ..."],
 "stages": {"mcq": {"items": 360, "calls": 360, "calls_per_item": 1, "input_tokens": 61000,
                    "max_output_tokens": 368640, "expected_output_tokens": null,
                    "checks": [{"name": "keys", "level": "ok", "detail": "credentials found"}]}}}
```

`problems` block the start (missing key, safety prompts not on this machine, changed release,
another job running); `warnings` don't (same run done before, uncommitted code). A pushback
conversation is 5 calls (`calls_per_item`). Token counts are estimates; turn them into money with
the provider's prices. The checks verify the release and take a few seconds, so don't re-plan on
every keystroke.

### Judge body and plan

```json
{"stages": ["open", "safety", "pushback"], "judges": null, "release": null, "releases": null, "limit": null,
 "confirm": false}
```

`judges`: null = the panel in config/judges.yaml. `releases` (a list) overrides `release`; scoring takes
the same `releases`. The plan gives, per judge and stage (summed over releases; `by_release` per release), `replies`,
`input_tokens` and `max_output_tokens`, plus total `calls`, `problems` and `ready`.

### Job

```json
{"id": "run-20261111T190000-1", "kind": "run", "status": "running", "error": null,
 "step": "open", "done": 412, "total": 450,
 "steps": {"mcq": {"done": 360, "total": 360}, "open": {"done": 52, "total": 90}},
 "request": {...}, "run_ids": ["..."], "log_dir": "runs/...", "started": "...", "finished": null}
```

`status`: `running`, `success` or `error` (with `error`). `done` counts finished items
(pushback: conversations); poll about once a second. When a run ends, its results are already in
the database, including a run that failed partway. Judge, then score, to see them on the
dashboard. There is no cancel yet.
