# mlkit

A reference kit for building a tabular scoring model outside Hypotrail. Agents propose features and pipelines; a launcher runs and counts every experiment under a budget; a separate evaluator job alone reads the held-out labels; each decision the kit takes is marked `HUMAN`, `RELAYED` or `PROXY`. A retained candidate leaves the kit as a score file per (entity, date) that Hypotrail imports, scores and compares.

It runs on a public twin only: Online Retail II, by Daqing Chen, from the UCI Machine Learning Repository, under CC BY 4.0 (Chen, D. (2012). Online Retail II [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D). The kit downloads it from UCI, checks it against the digests of `data.lock.json`, and commits none of it. Its patterns are meant to be copied by teams that build their own scoring.

## Status

Under construction. The builder, the frame, the reference run and the exporter run (chadlis/mlkit#3), and so do the launcher's pipelines, its exploration budget and its null run (chadlis/mlkit#4). The decision log with `decide` and `cite`, the stops with their exit 3 and exit 5, and the gate (chadlis/mlkit#5) run too. The guard of the conductor's marker file, which prevents both owner-word marks while a conductor runs (chadlis/mlkit#17), is in place; the conductor that will hold the file is not built yet. The roles, the conductor and the evaluator job do not run yet. The export follows the draft contract `contracts/ml-scores-1/`. The owner has approved the development framing in D-216 and D-217 on chadlis/hypotrail#75. The end-to-end test with Hypotrail is a strict expected failure until Hypotrail's ranking Track imports, assesses and compares.

**The development gate is open.** The framing, leakage and training answers have source-linked RELAYED records in `answers.yaml`. They open `mlkit run` and `mlkit export`. The remaining modelling and evaluation questions still block evaluation. Evidence ranks `HUMAN` > `RELAYED` > `PROXY`. A relay records the owner's exact words, their HTTPS source and the agent that copied them. It carries no authentication. `mlkit status` shows the mark of each answer.

The launcher checks the reference rule and candidate pipelines against `features.yaml` and screens their features on mature dev Items before fitting or scoring. The committed frame sets `leakage.ratio_to_ceiling` to 0.95, so the refusal threshold is 95% of the mean per-date recall ceiling. The recorded owner answer opens the development gate alongside the four framing answers. A launch that uses a frame without the ratio exits 4 with `LEAKAGE_THRESHOLD_MISSING` after the gate opens. See the feature screen in `docs/design.md`.

The three training-only dates in early 2010 give the first development dates a mature training fold. The launcher requires both labels in each of the first three development folds and reports how many later dates it excluded under the shared policy.

`mlkit data-report` describes the training fold for the declared 2011-03-01 date in an ignored HTML file. The baseline examples fit a dummy classifier, logistic regression or a histogram gradient boosting classifier through the counted launcher. Add `--dev-diagnostics` to a baseline run to write aggregate development diagnostics under `experiments/diagnostics/`.

## Layout

Planned modules are marked "later".

- `src/mlkit/`: the package.
  - `cli.py`: the `mlkit` command: `fetch`, `build`, `run --reference | --pipeline PATH [--null]`, `export`.
  - `fetch.py`, `xlsx.py`: the download of the twin against `data.lock.json`, and a standard-library reader of its `.xlsx`.
  - `build.py`: cleans the twin and builds the entity × date panel with a strict point-in-time join.
  - `frame.py`: the frozen frame (`frame.yaml`: entity, dates, horizon, label, windows, metric, budget, stop thresholds) and its digest.
  - `gate.py`: reads the phases of `questions.yaml` and the answers of `answers.yaml`, each a pointer to a line of the decision log; a `HUMAN` or valid `RELAYED` line counts. It guards `run` and `export` (and, later, `evaluate`).
  - `run.py`: the launcher, the only way to fit and score: the reference rule or a pipeline, each with a null run under a permuted target; it checks the exploration budget before fitting and refuses a build that holds held-out References.
  - `roles.py` (later): the agent roles and the inputs each may read.
  - `decisions.py`: the decision log, its three marks and its citation. The conductor and evaluator cannot record owner words.
  - `status.py`: the read-only budget, run, stop and decision summary with the mark of each gate answer.
  - `markers.py`: the conductor's marker file, `experiments/conductor/<conduct_id>.json`, which the conductor will hold over its loop; `held` removes it when the block ends, on an error or SIGTERM too.
  - `stops.py`: the stop files under `stops/`, open until a `HUMAN` decision cites them. The launcher fires them: null run outside chance, candidates changed between check and fit, too good, stagnation, budget reached.
  - `conductor.py` (later): the automatic loop, under budget.
  - `evaluator.py`: the entry point of the evaluator job, the only writer of the held-out References.
  - `export.py`: the score file per (entity, date) for Hypotrail.
- `examples/`: pipelines the launcher runs; `second.py` is the end-to-end test's second candidate.
- `tests/`: tests on small synthetic frames. The public relay-source check in CI is opt-in for local runs. Tests use no model calls.
- `tests/e2e/`: the end-to-end tests with Hypotrail, run by `e2e.yml` only.
- `.github/workflows/`: `ci.yml` (pytest), `e2e.yml` (the end-to-end tests against the Hypotrail commit of `hypotrail.pin`) and, later, `evaluator.yml` (manual, in a protected environment). In `e2e.yml` the twin is downloaded by its own `fetch` job. If UCI cannot be reached, that job fails with "blocked: UCI download failed" and the `e2e` job shows as skipped, so a download outage is never read as a test result.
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

Hypotrail's `import ml` accepts only its temporal regression Track today; a ranking Track for (entity, date) scores is planned there. The export's columns are fixed by the draft contract `ml-scores/1` (`contracts/ml-scores-1/`).

## Install

Needs [uv](https://docs.astral.sh/uv/) and Python 3.13.

```
uv sync --locked
uv run --locked pytest
```

## License

Not chosen yet.
