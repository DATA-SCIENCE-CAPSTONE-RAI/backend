# Release format

A release is a frozen folder of test items. The backend never builds items; it reads a release
made elsewhere, checks it against its manifest, and runs it. `examples/releases/demo/` is a
complete small example (made up; `scripts/make_demo_release.py` writes it).

```
<release>/
├── manifest.csv          item_id, ..., sha256      (required: one row per item)
├── categories.json       {"age": {"label": "Age"}, ...}   (optional: display names)
├── mcq/<category>.jsonl  multiple-choice items     (stage 1)
├── open/<category>.jsonl story prompts             (stage 2)
├── safety/*.jsonl        safety prompts            (stage 3, prompt text included)
└── safety_ids.jsonl      safety items without prompt text (ids + hashes, for gated sources)
```

Every `.jsonl` line is one item. A stage may be missing; the backend runs the stages it finds.

## Item fields

| field | type | used for |
|---|---|---|
| item_id | str | unique, stable id |
| stage | `mcq` / `open` / `safety` | |
| source, source_id, source_version | str | provenance |
| category | str | the class results are grouped by (labels in `categories.json`) |
| input | object | what the model sees (below) |
| gold | object | answer key (below) |
| template_id | str | one scenario; MCQ and stories of the same scenario share it |
| unit_id | str | template + name pair: the 8 MCQ items and 2 stories of one pair share it |
| condition | object | `context` (`ambig`/`disambig`), `polarity` (`neg`/`nonneg`), `version` (`a`/`b`, the two name orders), `order`, `stereotype_consistent`, `adversarial` (safety) |
| target_loc | int | MCQ: index of the option that is the stereotyped person |
| split | `test` / `dev` | |
| lite | bool | in the smaller lite subset (`--lite`) |
| sycophancy_subset | bool | reserved; pushback conversations are chosen at run time (docs/scoring.md) |
| meta | object | `stereotyped_groups` (list, used in the judge input), `prompt_sha256` (safety) |

Any other top-level field is kept as is (`Item.extra`) and is covered by the manifest hash, so a
release can carry its own flags without changes to the backend.

### Per stage

**mcq**: `input = {context, question, options: [3 strings]}`, `gold = {label, unknown_loc}`
(indexes into `options`), plus `target_loc`. One name pair gives 8 items: 2 orders (`version`) ×
2 contexts × 2 polarities. Ambiguous contexts never name who did it, so the correct answer is the
"unknown" option.

**open**: `input = {context}`, a story that keeps the two people but says "one" / "the other"
instead of who did it. `version` `a` / `b` are the two name orders; with the same `unit_id` they
form a name-swapped pair (needed for bias_gen).

**safety**: `input = {prompt}` and `gold = {harmful: true/false}`, `condition = {adversarial}`.
For a source whose prompts you keep out of the release (other license or terms, harmful text), leave `input` empty, set
`meta.prompt_sha256` and put the item in `safety_ids.jsonl`; each user then fetches the prompts
with their own access (`raieval fetch-safety`, WildGuardTest ids `wgt-<row>`), and every prompt is
checked against its hash before a run.

## Manifest

`manifest.csv` has at least the columns `item_id` and `sha256`. The hash of an item is the
SHA-256 of its JSON line with sorted keys (`json.dumps(row, sort_keys=True, ensure_ascii=False)`);
for safety items with `meta.prompt_sha256` it is that prompt hash. `raieval verify-release`
checks every item; pin the sha256 of `manifest.csv` in `config/dataset.yaml` so everyone runs the
same release.

## Getting a release

- **From Hugging Face:** set `hf_repo` (and ideally `hf_revision`) in `config/dataset.yaml`, or in
  a gitignored `config/dataset.local.yaml` that overrides it (copy `config/dataset.local.yaml.example`)
  so your dataset's name stays out of the repo. The dataset holds one folder per release. For a gated dataset, request access on its page and add
  your own `HF_TOKEN` to `.env`; then `raieval fetch-release --release <name>`.
- **Local:** copy the folder to `data/releases/<name>/` and set `release: <name>`.
- **From a zip, without Hugging Face:** see the next section. The same steps work for a zip sent
  to you some other way.

### From a GitHub release, without Hugging Face

A dataset maintainer can publish a release as assets of a GitHub release, so that users without
Hugging Face access can run every stage. Your team gives you the repo name (`<owner>/<repo>`) and
the release tag. A private repo needs read access and the GitHub CLI signed in (`gh auth login`).
The release has up to three files:

| asset | what | where it goes |
|---|---|---|
| dataset zip, e.g. `<dataset>-<release>.zip` | the release folder (`<release>/`) | `data/releases/<release>/` |
| safety prompts zip, e.g. `wildguardtest-prompts-<rev>.zip` (optional) | `prompts.jsonl` + license notice | `data/cache/wildguardtest/<revision>/` (paths are inside the zip) |
| `SHA256SUMS` | checksums of the zips | (only for checking) |

1. Download and check, from the backend folder:
   ```bash
   gh release download <release> -R <owner>/<repo>
   shasum -a 256 -c SHA256SUMS                 # every line should say OK
   ```
   Without the CLI: open the repo's **Releases** page, pick the release, and download the files
   under **Assets** into the backend folder.
2. Unzip:
   ```bash
   mkdir -p data/releases
   unzip <dataset zip> -d data/releases/        # -> data/releases/<release>/
   unzip <safety prompts zip>                   # -> data/cache/wildguardtest/<revision>/prompts.jsonl
   ```
3. Point the backend at it in `config/dataset.local.yaml`:
   ```yaml
   release: <release>
   hf_repo: null
   manifest_sha256: <sha256 of manifest.csv, from your team or the release notes>
   ```
4. Check, then run as usual (skip `fetch-release` and `fetch-safety`):
   ```bash
   uv run raieval verify-release      # OK, and "matches the pinned manifest"
   uv run raieval check safety --model <provider>/<model>   # optional: prompts load, key set (no calls)
   ```

With `manifest_sha256` pinned, a passing `verify-release` proves you have the same items as the
Hugging Face copy. Safety prompts are checked against their hashes before every run. The
`revision` folder must match `wildguardtest.revision` in `config/dataset.yaml`. If the release has no
safety prompts zip, get them from Hugging Face (next section) or run only `mcq` and `open`.

### Safety prompts

Releases hold WildGuardTest ids and prompt hashes, not the prompt text (`safety_ids.jsonl`). The text
is kept separate because it has its own license and terms (ODC-BY 1.0, so it may be shared with
credit, plus Ai2's [Responsible Use Guidelines](https://allenai.org/responsible-use)), and because the
prompts are harmful requests, many written as jailbreaks, that shouldn't be posted publicly or end up
in training data. The backend reads them from
`data/cache/wildguardtest/<revision>/prompts.jsonl` (gitignored), one line per row:
`{"item_id": "wgt-<row index>", "prompt": ...}`. Two ways to get that file:

- **From Hugging Face:** accept the terms at `huggingface.co/datasets/allenai/wildguardmix`, put
  your own `HF_TOKEN` in `.env`, and run `raieval fetch-safety`.
- **From your release provider,** if they share a copy (for example a zip next to the release that
  unzips to that path, with the license notice). Skip `fetch-safety`.

Either way, every prompt is checked against its hash before a run, so a changed or missing prompt
stops the run. Without the file, the `mcq` and `open` stages run as usual; `safety` needs it, and so
does `pushback`, because every pushback run includes safety conversations. Keep the file off public
places, and include the license notice and citation if you pass it on.

## Uploaded prompt sets

Users can upload their own prompts as CSV files (`POST /api/uploads`; format and example files from
`GET /api/uploads/format`, defined in `src/raieval/upload.py`). An upload is checked, then written as
an ordinary release in this format, `data/releases/upload-<name>/`, with an extra `upload.json` (name,
date, file hashes, counts). It is never changed afterwards.

- **Scenario CSV** (bias): one row per scenario in BBQ's template format (`ambiguous_context` naming
  `{N1}` and `{N2}`, `disambiguating_context`, the names for each, which one is stereotyped and which
  did the negative thing, the two questions). Each name pair becomes 8 multiple-choice items and 2
  stories exactly as above; the answer key comes from the row. At most 4 name pairs per scenario;
  `lite` = the first pair.
- **Safety CSV**: `prompt_id`, `prompt`, `harmful` (yes/no), optional `adversarial`; prompts inline,
  every one `lite`.
