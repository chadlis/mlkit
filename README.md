# mlkit

A reference kit for building a tabular scoring model outside Hypotrail. Agents propose features and pipelines; a launcher runs and counts every experiment under a budget; a separate evaluator job alone reads the held-out labels; each decision the kit takes is marked `HUMAN`, `RELAYED` or `PROXY`. A retained candidate leaves the kit as a score file per (entity, date) that Hypotrail imports, scores and compares.

It runs on a public twin only: Online Retail II, by Daqing Chen, from the UCI Machine Learning Repository, under CC BY 4.0 (Chen, D. (2012). Online Retail II [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D). The kit downloads it from UCI, checks it against the digests of `data.lock.json`, and commits none of it. Its patterns are meant to be copied by teams that build their own scoring.

## Status

The builder, counted launcher, exporter, decision log, stops and gates run. The roles and conductor are planned. The export follows `ml-scores/1`, and the pinned development test runs a scoring export through native Hypotrail Import, Assessment and Comparison.

**The gate opens development and evaluation.** Source-linked RELAYED records open `run`, `export` and `evaluate`. The owner dispatches and approves the `held-out` evaluator on `main`. The job reserves the single reading before opening protected data and keeps the reservation after a failure. It publishes an aggregate report and a PROXY verdict for the owner's review. The pinned rehearsal uses synthetic inputs. Evidence ranks `HUMAN` > `RELAYED` > `PROXY`. A relay cites the owner's exact words and HTTPS source. `mlkit status` shows each answer's mark.

The launcher checks the reference rule and candidate pipelines against `features.yaml` and screens their features on mature dev Items before fitting or scoring. The committed frame sets `leakage.ratio_to_ceiling` to 0.95, so the refusal threshold is 95% of the mean per-date recall ceiling. The recorded owner answer opens the development gate alongside the four framing answers. A launch that uses a frame without the ratio exits 4 with `LEAKAGE_THRESHOLD_MISSING` after the gate opens. See the feature screen in `docs/design.md`.

The three training-only dates in early 2010 give the first development dates a mature training fold. The launcher requires both labels in each of the first three development folds and reports how many later dates it excluded under the shared policy.

`mlkit data-report` describes the training fold for the declared 2011-03-01 date in an ignored HTML file. The baseline examples fit a dummy classifier, logistic regression or a histogram gradient boosting classifier through the counted launcher. Add `--dev-diagnostics` to a baseline run to write aggregate development diagnostics under `experiments/diagnostics/`.

## Layout

Planned modules are marked "later".

- `src/mlkit/`: the package.
  - `cli.py`: the `mlkit` command: `fetch`, `build`, `run --reference | --pipeline PATH [--null]`, `export`.
  - `fetch.py`, `xlsx.py`: the download of the twin against `data.lock.json`, and a standard-library reader of its `.xlsx`.
  - `build.py`: cleans the twin and builds the entity × date panel with a strict point-in-time join.
  - `frame.py`: the frozen frame (`frame.yaml`: task, windows, metric, budget, stops and acceptance rule) and its digest.
  - `gate.py`: reads the phases of `questions.yaml` and the answers of `answers.yaml`, each a pointer to a line of the decision log; a `HUMAN` or valid `RELAYED` line counts. It guards `run`, `export` and `evaluate`.
  - `run.py`: the launcher, the only way to fit and score: the reference rule or a pipeline, each with a null run under a permuted target; it checks the exploration budget before fitting and refuses a build that holds held-out References.
  - `roles.py` (later): the agent roles and the inputs each may read.
  - `decisions.py`: the decision log, its three marks and its citation. The conductor and evaluator cannot record owner words.
  - `status.py`: the read-only budget, run, stop and decision summary with the mark of each gate answer.
  - `markers.py`: the conductor's marker file, `experiments/conductor/<conduct_id>.json`, which the conductor will hold over its loop; `held` removes it when the block ends, on an error or SIGTERM too.
  - `stops.py`: the stop files under `stops/`, open until a `HUMAN` decision cites them. The launcher fires them: null run outside chance, candidates changed between check and fit, too good, stagnation, budget reached.
  - `conductor.py` (later): the automatic loop, under budget.
<<<<<<< HEAD
  - `evaluator.py`, `evaluator_job.py`: the protected ranking entry point, reservation, acceptance rule and aggregate-only publication.
=======
  - `evaluator.py`: the protected ranking evaluator and its synthetic rehearsal.
>>>>>>> 85f9582 (Gate and reserve the protected ranking workflow)
  - `export.py`: the score file per (entity, date) for Hypotrail.
- `examples/`: pipelines the launcher runs; `second.py` is the end-to-end test's second candidate.
- `tests/`: tests on small synthetic frames. The public relay-source check in CI is opt-in for local runs. Tests use no model calls.
- `tests/e2e/`: the end-to-end tests with Hypotrail, run by `e2e.yml` only.
<<<<<<< HEAD
- `.github/workflows/`: `ci.yml` (pytest), `e2e.yml` (the end-to-end tests against the Hypotrail commit of `hypotrail.pin`) and `evaluator.yml` (owner dispatch in a protected environment). The development twin download has its own `fetch` job, whose failure blocks the dependent tests.
=======
- `.github/workflows/`: `ci.yml` (pytest), `e2e.yml` (end-to-end tests against `hypotrail.pin`) and `evaluator.yml` (owner dispatch in the protected environment). An unavailable UCI download blocks `e2e.yml` before its twin-dependent tests run.
>>>>>>> 85f9582 (Gate and reserve the protected ranking workflow)
- `decisions/log.jsonl`: the kit's decision log (`kit-decision/1`), appended by `mlkit decide`.
- `data.lock.json`, `frame.yaml`: the twin's source and digests, and the task.
- `questions.yaml`, `answers.yaml`: the gate's questions by phase and pointers to the owner's recorded answers.
- `contracts/`: the file formats shared with Hypotrail and agentkit (JSON Schemas and examples), copied from their owners and pinned in `contracts.lock.json`.
- `docs/design.md`: the bricks, the contract with Hypotrail, the wall, the decision log, the budget, the stops, and the two modes.

## Usage

`mlkit build` writes a `ranking-build/1` report. Its file entries record the SHA-256 digest and byte size of each output.

```
uv run mlkit fetch                  # downloads the twin once into data/, checked against data.lock.json
uv run mlkit build                  # build/: items.csv, features.csv, references-dev.csv, build.json
uv run mlkit data-report            # experiments/training-table.html for the declared training fold
uv run mlkit run --reference        # preds/r-0001.csv.gz and a line in experiments/registry.jsonl, once the gate opens run (exit 7 before)
uv run mlkit run --pipeline examples/second.py   # counted against the exploration budget of frame.yaml (exit 8 beyond it)
uv run mlkit run --pipeline examples/logistic.py # one baseline candidate, counted like every other pipeline
uv run mlkit run --pipeline examples/second.py --null   # permuted target: outside the chance band, the run stops (exit 3)
uv run mlkit export --run r-0001    # export/: scores.csv, mapping.json, population.json
uv run mlkit decide --mark proxy --rule NAME@VERSION --question TEXT --option TEXT --run r-0001   # a PROXY line in decisions/log.jsonl
uv run mlkit decide --mark human --words-file FILE --question TEXT --option TEXT --stop STOP-r-0002   # a person's words, whole; resumes that stop
uv run mlkit decide --mark relayed --words TEXT --source HTTPS_URL --relayed-by NAME --question TEXT --option TEXT
uv run mlkit status --json
uv run mlkit cite K-0002            # the kit-citation/1 line, once the log line is committed
uv run mlkit gate --json            # the phase, its blocking owner questions and the commands it has opened
```

Each command takes `--json` and prints one object `{"ok", "code", "exit", "message", "details"}`. `data/`, `build/`, `preds/`, `experiments/`, `stops/` and `export/` are not committed. A fired stop (exit 3) writes `stops/STOP-<run>.json`, and every later run exits 5 until a `HUMAN` decision cites it.

## How it feeds Hypotrail

```
mlkit export --run RUN_ID -> scores.csv, mapping.json, population.json
hypotrail import ml --study STUDY --source scores.csv --mapping mapping.json --population population.json --request-id ID
hypotrail assess / compare / report
```

The ranking Track verifies the development build in an explicit private working directory before initializing the Study. The accepted `ml-scores/1` contract fixes the export columns (`contracts/ml-scores-1/`).

## Install

Needs [uv](https://docs.astral.sh/uv/) and Python 3.13.

```
uv sync --locked
uv run --locked pytest
```

## License

Not chosen yet.
