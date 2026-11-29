# The held-out reading: the owner's steps

The project has one held-out reading (`frame.yaml`, `budget.held_out_readings: 1`). Only the repository owner, `chadlis`, can start it, approve it and confirm its verdict. No agent dispatches the evaluator, approves it, reads held-out data or writes a `HUMAN` mark (`AGENTS.md`). This page lists the steps in order. `docs/design.md` (sections 3, 5 and "Acceptance and the evaluator rehearsal") is the contract. `src/mlkit/evaluator_admission.py` and `.github/workflows/evaluator.yml` are what the job actually checks.

State on `main` at `1d661bc`, checked on 2026-11-29:

- `uv run mlkit gate --json` reports no blocking question, `phase` null, and opens `run`, `export` and `evaluate`. The three evaluation answers (K-0014 held-out dates, K-0015 single reading, K-0016 acceptance rule) are counted `RELAYED` records.
- `frame.yaml` declares the acceptance rule. The Control is `r-0001`. The Candidate is accepted only when the lower bound of the 95% M2 paired entity bootstrap interval of Candidate minus Control recall exceeds 0 and the observed delta is at least 0.01. Otherwise, including when no interval is available, the verdict is `keep_control`. The evaluator refuses a frame that holds another rule.
- The tag `refs/tags/mlkit-held-out-reading-spent` does not exist, so the reading is unspent. `evaluator.yml` has no run.
- The repository is public. This session could not read the `held-out` environment's settings, so step 1 is yours to check.

This is a dated snapshot. Just before you dispatch, run `uv run mlkit gate --json` again and check that the tag is still absent (`git ls-remote --tags origin mlkit-held-out-reading-spent` prints nothing).

## 1. Set up the `held-out` environment before the first dispatch

The repository is public. GitHub offers environments, required reviewers and deployment branch rules for public repositories on every plan ([Deployments and environments](https://docs.github.com/en/actions/reference/workflows-and-actions/deployments-and-environments)). Create the environment first. A run that references a missing environment creates one with no protection rules ([Managing environments for deployment](https://docs.github.com/en/actions/how-tos/deploy/configure-and-manage-deployments/manage-environments)). The workflow's `check-environment` job reads the settings through the API before any job references the environment. If a setting differs from the list below, it refuses with exit 9 and nothing is spent.

In **Settings → Environments**, create or open `held-out` and set:

| Setting | Value | Why the job requires it |
|---|---|---|
| Name | `held-out` | The workflow and the admission code use this name |
| Required reviewers | One reviewer only: the user `chadlis`. No team, no second person | Admission accepts exactly one required-reviewer rule naming the owner's account (id 10175112) |
| Prevent self-review | Off | You dispatch and approve the same run. With the option on, "users who initiate a deployment cannot approve the deployment job, even if they are a required reviewer" |
| Deployment branches and tags | Selected branches and tags, with one rule: branch `main`. No tag rule | Admission requires custom branch policies, `protected_branches` false, and exactly one policy, the branch `main` |
| Environment secrets | None | The workflow uses no secret |

Wait timers and custom protection rules are not checked. Do not use the administrator bypass for this run: a bypassed job records no approval, so the reserve step refuses it (`EVALUATOR_APPROVAL_REQUIRED`, exit 9) and nothing is spent. GitHub allows administrators to bypass by default. You can turn bypassing off for the environment ([Deployments and environments](https://docs.github.com/en/actions/reference/workflows-and-actions/deployments-and-environments)).

## 2. Choose the frozen Candidate

The Candidate is a pipeline file `examples/NAME.py` tracked on `main` at the commit you dispatch. Its `CANDIDATES` list must hold exactly one parameter set, or be absent, which counts as one empty set. Each feature it declares must be registered in `features.yaml`. The evaluator also screens the declared features and the `r-0001` recency feature for leakage on the development dates before any Candidate code runs. The committed examples, `dummy.py`, `logistic.py`, `hist_gradient_boosting.py` and `second.py`, each declare one parameter set. Which one you read is your decision, and you get one reading. To read a new Candidate, merge it to `main` through a pull request before you dispatch.

Some refusals come only after the reservation and still spend the reading: the twin's download from UCI and its digest check, the leakage screen, the training-fold requirement (`INITIAL_TRAINING_UNAVAILABLE`), and any failure of the Candidate's code. Clear them on the development dates before you dispatch. None of these checks reads held-out data or spends the reading:

```
uv run mlkit fetch                                   # the twin downloads and matches data.lock.json
uv run mlkit build
uv run mlkit run --reference                         # r-0001, if this checkout has no such run yet
uv run mlkit run --pipeline examples/NAME.py         # the same leakage screen and training rule; counted in the exploration budget
```

The last command spends one comparison of the exploration budget. The rehearsals in "Acceptance and the evaluator rehearsal" of `docs/design.md` exercise the job's path on synthetic inputs with their own generated Candidate, so they do not check your choice.

## 3. Dispatch on `main`, signed in as `chadlis`

In **Actions → evaluator → Run workflow**, pick the branch `main`, enter `examples/NAME.py` as `candidate`, and click **Run workflow** ([Manually running a workflow](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/manually-run-a-workflow)). The command-line equivalent is:

```
gh workflow run evaluator.yml -R chadlis/mlkit --ref main -f candidate=examples/NAME.py
```

The jobs run only for a `workflow_dispatch` on `main` in `chadlis/mlkit`, by the owner's account, on attempt 1. Never use **Re-run** on this workflow. A re-run of all jobs is skipped by the jobs' condition, and a re-run of failed jobs is refused by admission (exit 9). Once the reservation exists, a new dispatch is refused as spent (exit 8). `check-environment` runs first. If it fails, nothing is spent: fix the cause it names and dispatch again.

## 4. Approve the protected job

When `check-environment` passes, `held-out-reading` waits for review. Open the run, then open the review request. Select `held-out`, add a comment if you want, and click **Approve and deploy** ([Reviewing deployments](https://docs.github.com/en/actions/how-tos/deploy/configure-and-manage-deployments/review-deployments)). **Reject** spends nothing.

After approval the job installs the locked dependencies and Hypotrail at `hypotrail.pin`, builds the isolated worker, and verifies the frozen Candidate, the frame, the data lock and the pin against the dispatched commit. A refusal at these steps spends nothing. The reserve step then checks GitHub's approval record for your account and this environment. It creates the tag `refs/tags/mlkit-held-out-reading-spent` at the dispatched commit (D-273). From that point the reading is spent, even if a later step fails or the run is cancelled. A failing evaluator step prints "The project reading remains reserved." A cancellation or a failed upload prints nothing, but the reading is spent all the same. Do not delete the tag. The kit offers no return procedure: freeing the reading again would take a new owner decision.

## 5. Read the aggregate report

The run's summary page shows `aggregate.md`. The artifact `aggregate` holds the only three files that leave the job:

```
gh run download RUN_ID -R chadlis/mlkit -n aggregate -D aggregate-RUN_ID
```

Keep a copy, because GitHub deletes artifacts after the repository's retention period.

- `aggregate.json` (`kit-aggregate/1`): the kit commit, the Candidate, the frame digest, `reading` (`number` 1 of `allowed` 1, the run URL, the actor), the counts, and the aggregates `recall.control`, `recall.candidate`, `recall.delta` with its interval, `bootstrap.usable_resamples`, `bootstrap.omitted_dates` and `training.excluded_dates`. Its `decision` is null by design (D-271).
- `review.json` (`ranking-evaluation-review/1`): the receipt of the job's proxy Decision. It holds the verdict (`accepted` or `keep_control`) under the rule `mlkit-ranking-acceptance@1`, the source (the owner's round 5 message and the frame digest), the delta, the interval, the usable resamples and the omitted dates. The job's Study, where that Decision was recorded, is deleted with the job.

Check that `frame_digest` matches `uv run mlkit status --json` at the dispatched commit. Then check the verdict against the rule by hand: `accepted` requires `interval[0] > 0` and `delta >= 0.01`. The verdict is `PROXY` evidence: a rule applied it, and nobody has confirmed it yet.

## 6. Confirm the verdict by Record

Confirmation happens in Hypotrail at `hypotrail.pin`, in an ordinary ranking Study of the twin, such as your development Study. `review import` refuses a protected or non-ranking Study. The kit does not depend on Hypotrail, so run these commands from a Hypotrail checkout at the pin (`git -C hypotrail checkout $(cat hypotrail.pin)`, then `uv sync` in it), or install it into the kit's environment with `uv pip install ./hypotrail`, as the workflow does.

```
uv run python -m hypotrail status --study DIR --json          # read write_sequence
uv run python -m hypotrail review import --study DIR --receipt aggregate-RUN_ID/review.json --read-sequence N --json
```

`status --json` then lists the receipt under `ranking_reviews` as pending. In the VS Code panel, the question "Confirm the protected ranking verdict" shows the receipt's verdict. Use **Record** and type your own words. The Record cites the receipt and must carry the receipt's option, so it confirms the displayed verdict and cannot choose another one. If you do not agree with the verdict, do not Record it. Write your reasons in your own words where the owner decisions are kept (chadlis/hypotrail#75).

Your Record is the confirmation. Writing a kit decision-log line about the reading is optional, and only you may write it, with `mlkit decide --mark human --words-file FILE` (`docs/design.md`, section 4).
