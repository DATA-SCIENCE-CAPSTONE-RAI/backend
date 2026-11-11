# Reference scoring script

`score_fairness.py` and `config.json` are the evaluation team's reference implementation of the
scoring rules (draft v0.1, 2026-11-06), kept unchanged except for one comment (an internal
reference removed from the `min_weight` note). `src/raieval/score.py` ports their
scoring functions; `tests/test_score.py` runs this script as a separate process on the same
inputs (`raieval method-export` writes them) and requires identical numbers.

When the rules change, replace both files here with the new version and update the port until
the tests pass again.
