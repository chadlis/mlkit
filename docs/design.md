# mlkit design

This is the contract of the kit. It says what each brick does and never does, what the kit hands to Hypotrail, who may read what, how decisions are marked, what bounds the spending, where the kit stops, and how a person or the conductor drives it.

The kit is the producer side: its agents propose, its launcher fits, scores and counts, and a retained candidate leaves as a score file. Hypotrail is the evaluator side: it imports the scores, scores them against its References, compares two candidates under one protocol and records the decision. Nothing flows back from Hypotrail into the kit's agents except what a person chooses to tell them.

The public twin is Online Retail II (UCI Machine Learning Repository, dataset 502): the transactions of an online retailer from December 2009 to December 2011, with cancellations, placeholder codes and lines without a customer. It is under CC BY 4.0; the kit cites it (Chen, D. (2012). Online Retail II [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D), downloads it, checks it against a lock, and commits none of it.

The population has two declared limits. [Owner decision D-216](https://github.com/chadlis/hypotrail/issues/75#issuecomment-7223332432)

- There is no recency window. A customer with any purchase strictly before an as-of date remains eligible, including after a long period without a purchase.
- The build drops rows without a customer id, about 23% of the source rows. The resulting population cannot represent those purchases.

The builder uses `pandas.merge_asof(direction="backward", allow_exact_matches=False)` per customer to find the last purchase before each prediction time. Recency, distinct invoice count and total amount use the purchase history through that match. Tests rebuild the features from a truncated source and check them against an independent SQLite query over synthetic data.

## 1. The bricks

| Brick | Does | Never does |
|---|---|---|
| **Builder** (`build.py`) | Downloads the twin, checks its digest against `data.lock.json`, cleans it by declared rules, and builds the entity × date panel: one row per (customer, as-of date), features from data before the date, the label from the horizon after it, and a maturity flag | Uses data after the as-of date in a feature; writes held-out labels where the kit's agents can read them; commits the data |
| **Frame** (`frame.py`, `frame.yaml`) | Freezes the entity, the as-of dates, the horizon, the label, the dev windows, the held-out dates, the metric, the budget and the stop thresholds. Its digest keys every run | Changes without a commit, a new digest and a recorded owner decision marked `HUMAN` or `RELAYED` |
| **Gate** (`gate.py`, `questions.yaml`, `answers.yaml`) | Lists the blocking questions per phase (framing, data, target, modelling, evaluation) and which commands each phase opens | Counts a rule-based answer, a malformed relay or an example |
| **Launcher** (`run.py`) | The only way to fit and score. Runs `--reference`, `--pipeline PATH`, or `--null` (permuted target); checks the feature registry, the leakage screen and the budget before fitting; appends each run, refused ones included, to `experiments/registry.jsonl` | Reads held-out labels; fits a raw grid search it cannot count; spends beyond the budget; lets a run start while a stop is open |
| **Roles** (`roles.py`) | Declares the agent roles and the files each may read: `data-analyst`, `explorer`, `feature-builder`, `leak-reviewer`, `validator`, `pedagogue`. A role receives a bundle of its allowed inputs, with their digests | Hands a role a file outside its list; shows the leak reviewer the results; lets a role change its own inputs |
| **Decision log** (`decisions.py`) | Appends the kit's protocol decisions, each marked `HUMAN`, `RELAYED` or `PROXY` | Lets a `PROXY` decision stand without its rule, lets the conductor or evaluator write owner words, or writes into a Hypotrail Study |
| **Conductor** (`conductor.py`) | In automatic mode, asks the roles for candidates and runs them through the launcher, within the budget; records rule-based choices as `PROXY`; parks on a stop | Answers a gate question; resumes a stop; raises the budget; calls the evaluator job |
| **Evaluator job** (`evaluator.py`, `.github/workflows/evaluator.yml`) | The only reader of held-out labels: it scores a frozen candidate on the held-out dates, within its reading budget, and publishes an aggregate report | Runs from a local session; shows per-entity held-out results to an agent; reads a candidate made after the first reading |
| **Exporter** (`export.py`) | Writes the score file per (entity, date) of a retained run, and the mapping and population files Hypotrail reads | Writes a label into the export; edits a score; exports a run that was refused or not counted |
| **Status** (`mlkit status`, `mlkit gate`) | Read-only: runs, comparisons spent of the budget, open stops, gate state, decisions and their marks | Writes anything |

## 2. The contract with Hypotrail

### 2.1 Inside the kit: one file per (entity, date)

Each scored run writes `preds/<run_id>.csv.gz`: `entity_id`, `as_of`, `window`, `mature` (whether the horizon has elapsed), `label` (dev windows only), `score`. This file stays in the kit.

### 2.2 To Hypotrail: the export

`mlkit export --run RUN_ID` reads that file and writes, for one Partition:

- `scores.csv`: one row per (entity, date) Item, its Item ID and its score, and no label;
- `mapping.json`: the column names, the dataset digest, and what the kit declares about itself (the kit commit, the run id, the frame digest, the number of candidates compared before this one);
- `population.json`: the Item IDs of the Partition.

Then:

```
hypotrail import ml --study STUDY --source scores.csv --mapping mapping.json --population population.json --request-id ID
hypotrail assess ...
hypotrail compare --study STUDY --control ASSESSMENT_ID --candidate ASSESSMENT_ID
hypotrail report --study STUDY --out report.html
```

**The contract.** The export is `ml-scores/1`, and the builder's `items.csv` and References files are `ranking-items/1` and `ranking-reference/1`. They are owned by Hypotrail and copied in `contracts/ml-scores-1/` (D-172 on chadlis/hypotrail#75). The score file has the shape `import ml` already reads: a mapping with `row_id: item_id`, `y_pred: score` and `dataset_sha256` (the digest of `items.csv`), an Item ID `<entity_id>@<as_of>`, and a population of one Partition. Hypotrail's ranking Track accepts the format. The pinned development test stages the three verified build files in private scratch, initializes the Workload and runs the score exports through native Import, Assessment and Comparison. The published test result reports aggregate checks.

Claims about how the kit produced the scores are `declared` or `unknown`. The separate build verification checks the file bytes against their declared digests.

## 3. The wall

| Who | dev features and labels | dev results | held-out features | held-out labels | held-out per-entity results | held-out aggregate report |
|---|---|---|---|---|---|---|
| `data-analyst`, `feature-builder`, `explorer` | read, by role list | aggregates | never | never | never | after the decision only, if a person shares it |
| `leak-reviewer` | the feature registry and the pipeline code | never | never | never | never | never |
| `validator`, `pedagogue` | by role list | aggregates | never | never | never | after the decision only |
| Conductor | through the launcher only | registry | never | never | never | never |
| Agent guide (the person's chat session) | read | read | never | never | never | read |
| The person | read | read | read | in the evaluator job | after the decision | read |
| Evaluator job | — | — | read | read | writes, inside the job | writes |

Hypotrail's References (the labels it scores against) are read by Hypotrail only; on held-out dates, only inside the evaluator job.

The held-out dates from 1 June to 1 September 2011 exclude the end-of-year peak. [Owner decision](https://github.com/chadlis/hypotrail/issues/75#issuecomment-7235501369)

**What holds, and what does not.**
- The launcher and the roles refuse held-out files by path and by digest: a refusal in code, testable. It is a guard, not a wall: a process with a terminal can read any file it can reach.
- On the twin, the whole dataset is public. The kit demonstrates the pattern; it protects nothing that is not already public.
- A real wall comes from the place: held-out labels stored where only the evaluator job's identity can read them, and a job identity the agents do not have. The workflow runs in a protected GitHub environment with a required reviewer; the storage and the identities are the deploying team's to provide.

## 4. The decision log

`decisions/log.jsonl`, one JSON object per decision, in the form `kit-decision/1` (`contracts/kit-decision-1/`, owned by chadlis/agentkit; it adds `schema_version` to the fields below):

| Field | Value |
|---|---|
| `id`, `time` | A sequence id and a UTC timestamp |
| `question`, `option` | What was decided (a gate question, a stop, a candidate kept), and the option kept |
| `mark` | `HUMAN`, `RELAYED` or `PROXY` |
| `rule` | Required for `PROXY` and `RELAYED`. The relay uses the fixed rule `owner-relayed@1` |
| `words` | Required for `HUMAN` and `RELAYED`. A human's file is read whole. A relay copies the owner's exact words from their message |
| `source` | The HTTPS URL of the owner's message for `RELAYED`. In other decisions, an object of `run`, `stop` and `pull_request` (a pull request as `https://github.com/<owner>/<repo>/pull/<n>@<40-hex merge commit>`) |
| `relayed_by` | Required for `RELAYED`. The agent that copied the owner's words |
| `by` | The process that wrote the line (`conductor`, `cli`, `evaluator`) |

- A `PROXY` line without a `rule`, or a `HUMAN` line without `words`, is refused.
- Both owner-word marks use the same process and live-conductor guards. An escalation parks the branch and waits; it is never answered by a rule.
- The writing process is named by `MLKIT_PROCESS`, which the conductor and the evaluator entry point set for themselves and their children; unset, it is `cli`. A `HUMAN` line is written only by `mlkit decide --mark human --words-file FILE` in an unmarked process.
- The marker guards against accidental writes of owner words. A child process can reset `MLKIT_PROCESS`, and a shell that was never marked counts as `cli`. A reader evaluates the words and source recorded in the line.
- **The marker file.** `mlkit.markers.held` holds a marker file in the run directory, `experiments/conductor/<conduct_id>.json` (its pid and start time), written when the block it covers starts and removed when it ends, on an error, SIGINT or SIGTERM too. The conductor of K5 (chadlis/mlkit#7) will hold it over its loop. Until then only the tests write a marker. While any marker names a live pid, `decide` refuses `HUMAN` and `RELAYED` with exit 2 and `CONDUCTOR_RUNNING`, including when a child resets `MLKIT_PROCESS`. `held` names its marker directory, as an absolute path, in `MLKIT_CONDUCTOR_DIR` for its children, so that a child given another run directory looks there as well as in its own. A stale marker, whose pid is gone, is reported on stderr and ignored. A marker or directory that cannot be read refuses both marks with `CONDUCTOR_MARKER_UNREADABLE`.
- The marker file is a guard too, not a wall and not authentication. It does not cover SIGKILL or a power loss, which leave it stale; a child that resets `MLKIT_CONDUCTOR_DIR` and gives another run directory; a process the conductor did not start, outside the run directory; or a reused pid, which reads as live. A process can delete the file, and a person's command in the same run directory while the loop runs is refused as well.
- Gate answers count when the decision is `HUMAN` or a well-formed `RELAYED` line, answers the exact question and is outside the examples. A `PROXY` answer can be shown and opens no commands. The development commands can be open while later phases still have blocking questions. Read `details.open` to distinguish those states.
- Evidence ranks `HUMAN` > `RELAYED` > `PROXY`. [D-215](https://github.com/chadlis/hypotrail/issues/75#issuecomment-7223332432) authorizes a relay. Its words and source remain available in the log. The `mlkit status` text labels it "relayed" and JSON reports the `RELAYED` mark for both the decision and its gate answers.
- Offline, the CLI checks the HTTPS URL's form. It cannot establish the message contents, authorship or authenticity. CI verifies the verbatim words of each committed relay against its reviewed public GitHub comment. The test follows no redirects and fetches no arbitrary URL from the log. Locally, it runs with `MLKIT_VERIFY_RELAYED_SOURCES=1`. It reports an explicit offline skip by default. A newly cited comment must be reviewed before the online test can fetch it.
- `RELAYED` evidence opens framing gates only where those gates accept owner answers. A stop or leakage acknowledgement still follows its existing `HUMAN` rule.
- `HUMAN` means "a person's words were transcribed"; it does not authenticate anyone. The authenticated act is a pull request merged from a human account. The log says which.
- `mlkit cite ID` prints the line's citation (`kit-citation/1`), which a Hypotrail Decision may hold as its `source`. It derives `pr` for a `HUMAN` line citing a pull request in the ADR 0006 form and `human_unverified` for other `HUMAN` lines. It derives `relayed` for `RELAYED` and `none` for `PROXY`. The same level appears in `mlkit status --json`. The text status displays `human (human_unverified)` for that level and `relayed` for the `RELAYED` mark. [Owner decision, round 5](https://github.com/chadlis/hypotrail/issues/75#issuecomment-7235501369)
- Level `pr` means "cited, form-checked offline, not verified with the forge": `mlkit` checks the citation's form and never asks the forge whether that pull request exists or was merged at that commit (ADR 0006 point 5 in chadlis/hypotrail). A `HUMAN` line that cites a made-up pull request in the right form gets `pr`.
- These marks belong to the kit. They never become Decisions in a Hypotrail Study, and a Hypotrail Decision never becomes a kit mark: the two are reviewed apart.

## 5. The budget

In `frame.yaml`, so any change gives a new frame digest and goes through a pull request:

- **exploration budget**: the number of candidate comparisons allowed on the dev windows. A run that tunes compares several candidates and is counted for all of them. The count is checked before fitting: a run that would overshoot is refused and recorded, not started.
- **held-out reading**: one reservation for the project, recorded before the job reads protected inputs. The reservation binds the frame digest and remains spent on failure. A later reading exits 8. [Owner decision](https://github.com/chadlis/hypotrail/issues/75#issuecomment-7235501369)
  The durable reservation is the create-only Git tag `refs/tags/mlkit-held-out-reading-spent` at the dispatched commit. The job creates it after GitHub records the owner's approval in the `held-out` environment and before it reads protected inputs ([D-273](https://github.com/chadlis/hypotrail/issues/75#issuecomment-7237353408)). The job's own ledger binds the frame digest within the run. Agentkit counts its readings differently: one per Candidate and three in total, through `reservations.jsonl` (D-220, D-234). The reading notes in the copied `kit-aggregate/1` README describe Agentkit's job. The owner's steps are in `docs/held-out-reading.md`.
- **compute ceiling**: wall-clock seconds and runs per conductor cycle.

## 6. The stops

The launcher's exit codes, after the ancestor kit:

| Exit | Meaning |
|---|---|
| 0 | Done |
| 2 | Invalid input. A missing or non-conforming reference run is one case, told apart by its `code` |
| 3 | A stop rule fired: a gain above the "too good" threshold, stagnation over N runs, the budget reached, or a candidate count that changed between check and fit |
| 4 | A feature refused: not in the registry, or predictive alone beyond the leakage threshold without a written acknowledgement |
| 5 | An open stop blocks new runs |
| 6 | Data not produced by the traced build, unregistered columns, or the data contract broken |
| 7 | Gate reports a blocking question without a counted owner answer |
| 8 | Budget: this run would compare more candidates than the budget has left |
| 9 | Held-out data refused outside the evaluator job |

Every command prints, with `--json`, one object `{"ok", "code", "exit", "message", "details"}`. An exit number means something only with its repository: a reader of several repositories reads the `code`.

The thresholds are in `frame.yaml` (`stops`): a counted run is too good when its mean recall reaches a share of the mean ceiling min(1, k/P), stagnation fires after N counted runs without a minimum gain over the best, and the run that spends the last comparison of the budget stops. A fired stop rule writes `stops/STOP-<run>.json` with its rule and run. A stop is resumed only by a `HUMAN` decision that cites it. Its `source.stop` names the stop. The null run (permuted target) must score at chance; if it does not, the pipeline learns from noise and the run stops.

Stagnation signals that exploration should stop. Improvement needs separate evidence. [Owner decision](https://github.com/chadlis/hypotrail/issues/75#issuecomment-7235501369)

### Pre-fit feature screen

`features.yaml` in the kit work directory maps each registered feature name to its description. The launcher reads a pipeline's literal `FEATURES` list from the source before importing it. A pipeline without `FEATURES` uses the builder's standard feature columns. The launcher refuses unknown names with `FEATURE_UNREGISTERED` and supplies only the selected features alongside Item metadata. The fixed reference rule uses the registered `recency_days` feature.

The frame's owner fixed `leakage.ratio_to_ceiling` at 0.95. The gate requires the decision on this rule before opening `run` and `export`. Each dev date with positives has a recall ceiling of `min(1, k/P)`, where `k` is the number of selected Items and `P` is the number of positives. The launcher averages those ceilings, as it does for the "too good" stop. The ratio must be a finite number from zero through one. An absent ratio gives `LEAKAGE_THRESHOLD_MISSING` after the gate. An invalid ratio or the old absolute key gives `LEAKAGE_THRESHOLD_INVALID`. [Owner decision D-217](https://github.com/chadlis/hypotrail/issues/75#issuecomment-7223332432)

For each selected feature, the launcher ranks mature dev Items by that feature alone in both directions and takes the larger mean recall. Ranking the raw values requires no fit. The screen uses the original dev labels even with `--null`. A recall that reaches the configured ratio of the mean ceiling results in `FEATURE_LEAKAGE_REFUSED` before reference scoring or pipeline import, unless a written acknowledgement covers the feature, frame digest and canonical build-report digest.

### Training and evaluation dates

[D-231](https://github.com/chadlis/hypotrail/issues/75#issuecomment-7225276774) adds 2010-01-01, 2010-02-01 and 2010-03-01 solely to the training calendar. They use the same purchase history, population, features and label windows as the dev panel. The build keeps their rows in the digest-checked `kit_files` entry `training.csv`. The Hypotrail-facing `files` map, Items and References stay on the existing calendar.

For every evaluation date, the launcher selects only rows whose label window has closed by that date, using the same `trainable` rule as each fit. Before a feature screen, fit or score, it requires both training labels for each of the first three dev dates. If that requirement fails, the run refuses with `INITIAL_TRAINING_UNAVAILABLE`. A later evaluation date whose fold lacks either label is excluded for every method. The count appears in the run output and registry as `excluded_untrainable_dates`. An excluded date can still provide mature training rows for later dates. Null runs apply the same exclusion to their within-date permutations. Frames without the training section retain their legacy date selection.

[D-230](https://github.com/chadlis/hypotrail/issues/75#issuecomment-7225276774) declares 2011-03-01 as the single fold described by `mlkit data-report`. It uses the early training-only rows and the earlier dev rows whose label windows have closed by that date. The inputs to `skrub.TableReport` are the as-of dates, built-in features and training labels from that fold. The standalone `experiments/training-table.html` stays in the kit's ignored runtime directory.

The three baseline examples call `skrub.tabular_pipeline` with an explicit classifier for each counted fit. The dummy classifier learns the training prior. Logistic regression uses its declared iteration cap. Histogram gradient boosting disables its inner validation split with `early_stopping=False`, with its capacity and seed declared in its lone candidate. The existing recency reference stays available.

### Development diagnostics

With `--dev-diagnostics`, a run that keeps one declared classifier candidate can report on the exact fitted model and scored development Items of each date. The launcher checks each diagnostic date against the framed dev window and the fit's actual input dates before scikit-learn inspects the model. It stores aggregate permutation importance in the ranking Metric, partial dependence and calibration-curve points in `experiments/diagnostics/<run_id>.json`. A date with no positive References has no permutation-importance value. The report is descriptive and the candidate's probabilities and comparisons retain their original values.

The report requires the fitted positive-class probabilities to match the counted scores on every date. A mismatch leaves the counted run available and reports its ID with `DEV_DIAGNOSTICS_SCORE_MISMATCH`.

An acknowledgement is a complete `kit-decision/1` line marked `HUMAN`, with the person's words, question "Acknowledge leakage screen for FEATURE in frame FRAME_DIGEST and build BUILD_DIGEST?" and option `acknowledge`. The screen uses the same dev inputs the launcher will score. Its raw-feature ranking can flag a suspicious association for review, with the existing null check still exercised when the run proceeds.

## 7. Driving the kit

**Accompanied.** The person works in a chat session (the agent guide) with the kit's repository open. Before proposing a run, the guide reads `mlkit status` and `mlkit gate`: runs left in the budget, open stops, the phase. The person asks for a candidate; the guide asks the `explorer` role for a pipeline, or the person writes it. The launcher runs it and counts it. The guide then points to the registry line and the report; it shows numbers where they are written and does not retype them. A retained candidate is exported and imported into a dev Study of Hypotrail, where the person compares and decides in their own words. The guide says who made each choice: the person, a role, a `PROXY` rule, or the launcher.

**Automatic.** The conductor runs alone: it asks the roles for candidates, runs them through the launcher within the budget, records each rule-based choice as `PROXY`, and parks on any stop, gate, budget limit or reserved decision. It never reads held-out data and never starts the evaluator job. When the person returns, the agent guide reads the registry and the log and tells what happened: runs spent, `PROXY` decisions, parked stops, what waits for them. The guide does not iterate in this mode.

**The held-out reading**, in both modes, is the evaluator job, started by a person.

### Acceptance and the evaluator rehearsal

The gate now opens `evaluate`. The committed `acceptance` in `frame.yaml` declares `r-0001` as Control. Acceptance requires the lower bound of the 95% M2 paired entity bootstrap interval for Candidate minus Control recall to exceed zero, and the observed delta to reach 0.01. An unavailable interval gives `keep_control`. [Owner decision](https://github.com/chadlis/hypotrail/issues/75#issuecomment-7235501369)

The unit rehearsal applies the framed acceptance rule to generated aggregates. The end-to-end rehearsal generates its own workbook and frozen Candidate, imitates the evaluator job context, and goes through the pinned Hypotrail CLI. Run the unit rehearsal with `uv run --locked pytest -q tests/test_evaluator_adjudication.py`. For the pinned rehearsal, install Hypotrail at `hypotrail.pin`, build the worker on a Linux x86-64 Docker Engine with `uv run --locked --no-sync python -m mlkit.evaluator_sandbox .`, and put the returned image ID in `MLKIT_EVALUATOR_WORKER_IMAGE`. Then run `MLKIT_E2E=1 HYPOTRAIL_CHECKOUT=./hypotrail uv run --locked --no-sync pytest -q tests/e2e/test_held_out_rehearsal.py`.

The protected workflow reserves the project reading before invoking the evaluator. The runner verifies the frozen Candidate, frame and data lock and records the reservation in its job ledger. Before Candidate code runs, the launcher applies the existing development leakage screen to its declared features and to the `r-0001` recency feature. The counted launcher reproduces `r-0001` and fits the frozen Candidate using only mature earlier development and training-only labels. It passes held-out features to the Candidate without labels. After scoring succeeds, the evaluator computes the protected References in private scratch and sends both score exports, with one shared population, to Hypotrail for Import, Assessment, Comparison and report. The runner checks the frame digest before calculation and before publication, then validates the aggregate against the schema from the frozen kit commit. The project ledger refuses a replay with exit 8, and a local run is refused with exit 9 before data access.

The Candidate runs in an unprivileged Docker worker with a read-only image. Its input is the frozen code, declared training features and eligible training labels, and the declared features of prediction rows. The worker has no host mounts, job environment or network access. The job accepts only a bounded vector of finite scores. The workbook, build, References and publication paths stay with the evaluator.

Only `aggregate.json`, `aggregate.md` and `review.json` leave the job. The report includes aggregate recall, delta, interval, usable draws, omitted dates and shared training exclusions. The Hypotrail proxy Decision records the owner rule and its frame digest. The original Decision stays in the private Study. The review receipt gives the owner the proxy outcome for the panel's separate Record action. The inherited `kit-aggregate/1` Decision slot remains empty for this proxy. [Owner decision](https://github.com/chadlis/hypotrail/issues/75#issuecomment-7237036855)

## Open questions

1. **The export format.** Answered by D-172 on chadlis/hypotrail#75: `ml-scores/1` (section 2.2), a draft until M0 accepts it. The kit's first ticket produces it with the end-to-end test declared as a strict expected failure until Hypotrail's ranking Track imports and assesses (M1) and compares (M2).
2. **The twin's task.** D-172 proposes a generic one: any repeat purchase within 90 days, at monthly as-of dates, with the last three dates immature. The builder ticket builds it as a proposal for `frame.yaml`. Which task the public twin carries is still the owner's to accept, before mlkit is made public.
