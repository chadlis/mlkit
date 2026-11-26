# mlkit

A reference kit for building a tabular scoring model outside Hypotrail. Agents propose features and pipelines; a launcher runs and counts every experiment under a budget; a separate evaluator job alone reads the held-out labels; each decision the kit takes is marked `HUMAN` or `PROXY`. A retained candidate leaves the kit as a score file per (entity, date) that Hypotrail imports, scores and compares.

It runs on a public twin only: Online Retail II (UCI Machine Learning Repository, CC BY 4.0; Chen, D. (2012), https://doi.org/10.24432/C5CG6D). Its patterns are meant to be copied by teams that build their own scoring.

## Status

Under construction. Nothing runs yet: this repository holds the design (`docs/design.md`) and an empty package skeleton. The format Hypotrail will import is a draft contract in `contracts/ml-scores-1/`; the twin's task is proposed and awaits the owner (`docs/design.md`, "Open questions").

## Planned layout

- `src/mlkit/`: the package.
  - `build.py`: builds the entity × date panel of the twin from the downloaded file, checked against a lock.
  - `frame.py`: the frozen frame (entity, dates, horizon, label, windows, metric, budget, stop thresholds) and its digest.
  - `gate.py`: phase questions, answered by a person.
  - `run.py`: the launcher, the only way to fit and score a pipeline.
  - `roles.py`: the agent roles and the inputs each may read.
  - `decisions.py`: the decision log, with its `HUMAN` and `PROXY` marks.
  - `conductor.py`: the automatic loop, under budget.
  - `evaluator.py`: the entry point of the evaluator job.
  - `export.py`: the score file per (entity, date) for Hypotrail.
- `tests/`: offline tests on small synthetic frames; no network, no model call.
- `.github/workflows/`: `ci.yml` (pytest) and, later, `evaluator.yml` (manual, in a protected environment).
- `contracts/`: the file formats shared with Hypotrail and agentkit (JSON Schemas and examples), copied from their owners and pinned in `contracts.lock.json`.
- `docs/design.md`: the bricks, the contract with Hypotrail, the wall, the decision log, the budget, the stops, and the two modes.

## How it feeds Hypotrail

```
mlkit export --run RUN_ID -> scores.csv, mapping.json, population.json
hypotrail import ml --study STUDY --source scores.csv --mapping mapping.json --population population.json --request-id ID
hypotrail assess / compare / report
```

Hypotrail's `import ml` accepts only its temporal regression Track today; a ranking Track for (entity, date) scores is planned there. The export's columns are fixed by the draft contract `ml-scores/1` (`contracts/ml-scores-1/`).

## Install

Needs [uv](https://docs.astral.sh/uv/) and Python 3.13.

```
uv sync --locked
uv run --locked pytest
```

## License

Not chosen yet.
