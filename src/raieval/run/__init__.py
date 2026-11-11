"""Run a release through Inspect AI.

    datasets.py  release items -> Inspect Samples (whole item kept in sample metadata)
    tasks.py     one Inspect task per stage: bbq_mcq, bbg_open, wildguard_safety, sycon_pushback
    pushback.py  pushback conversations: which items, and the four messages after the first reply
    parse.py     reads the chosen option out of a multiple-choice reply (no LLM)
    export.py    Inspect logs -> the SQLite results database (docs/results-schema.md)

`raieval run` is the usual way in (checks, cost, a question, then the run). A task also runs
with the Inspect CLI, e.g.

    uv run inspect eval src/raieval/run/tasks.py@bbq_mcq -T lite=true --model mockllm/model
"""
