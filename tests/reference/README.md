# Reference scoring script

`score_fairness.py`, its parser `bbq_parser.py` and `config.json` are the evaluation team's
reference implementation of the scoring rules (v0.2, 2026-11-10), kept unchanged except for comments
(teammate names replaced by "the evaluation team", in the script and `config.json`, and an internal
reference removed from the `min_weight` note). `src/raieval/score.py` ports their scoring functions;
`tests/test_score.py` writes their inputs from our database (`raieval method-export`: a run folder
and one label file per test and judge), runs this script as a separate process, and requires the
same numbers for every judge.

When the rules change, replace these files with the new version and update the port until the
tests pass again.
