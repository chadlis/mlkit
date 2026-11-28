"""Run one frozen ranking evaluation and publish explicitly projected aggregates."""

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError

from mlkit import build, evaluator_context, export, features, fetch, frame, gate, run, stops
from mlkit.errors import EXIT_BUDGET, EXIT_DATA, EXIT_FEATURE, EXIT_INVALID, EXIT_OPEN_STOP, EXIT_STOP, KitError

WORKLOAD = "online_retail_ii"
SCORER = "ranking_recall_at_top_v1"
RULE = "mlkit-ranking-acceptance@1"
SOURCE = "https://github.com/chadlis/hypotrail/issues/75#issuecomment-7235501369"
AGGREGATE_SCHEMA = "contracts/kit-aggregate-1/aggregate.schema.json"
COMMIT = re.compile(r"[0-9a-f]{40}")
UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}")
CANDIDATE = re.compile(r"examples/[a-zA-Z_][a-zA-Z0-9_]*\.py")
RUN_ID = re.compile(r"[1-9][0-9]*")
SAFE_REFUSALS = {
    "FEATURE_LEAKAGE_REFUSED": (EXIT_FEATURE, "the development leakage screen refused a declared feature"),
    "LEAKAGE_THRESHOLD_INVALID": (EXIT_FEATURE, "the frame's leakage threshold is invalid"),
    "LEAKAGE_THRESHOLD_MISSING": (EXIT_FEATURE, "the frame requires the owner's leakage threshold"),
    "INITIAL_TRAINING_UNAVAILABLE": (EXIT_INVALID, "the first three development dates require trainable folds"),
    "NO_TRAINABLE_DEV_DATES": (EXIT_INVALID, "the training rule leaves no development Items to screen"),
    "CANDIDATES_CHANGED": (EXIT_STOP, "the imported Candidate differs from its frozen declaration"),
    "FEATURES_CHANGED": (EXIT_FEATURE, "the imported features differ from their frozen declaration"),
    "STOP_OPEN": (EXIT_OPEN_STOP, "an open stop blocks the evaluator"),
}


@dataclass(frozen=True)
class Inputs:
    frame: frame.Frame
    acceptance: frame.AcceptanceRule
    kit_commit: str
    candidate: bytes
    data_lock: bytes
    aggregate_schema: dict
    hypotrail_commit: str
    job_run: str


def _git(checkout: Path, *args: str) -> bytes:
    result = subprocess.run(["git", "-C", str(checkout), *args], capture_output=True, check=True)
    return result.stdout


def _frozen_file(checkout: Path, commit: str, name: str) -> bytes:
    entry = checkout / name
    if entry.resolve(strict=True) != entry.absolute():
        raise ValueError
    data = build.read_build_artifact(entry)
    if data is None or data != _git(checkout, "cat-file", "blob", f"{commit}:{name}"):
        raise ValueError
    return data


def preflight(args) -> Inputs:
    """Check public input declarations before reserving the project's only reading."""
    evaluator_context.require()
    checkout = args.workdir.resolve()
    commit = os.environ.get("GITHUB_SHA", "")
    job_id = os.environ.get("GITHUB_RUN_ID", "")
    try:
        if not (COMMIT.fullmatch(commit) and RUN_ID.fullmatch(job_id) and CANDIDATE.fullmatch(args.candidate)):
            raise ValueError
        if _git(checkout, "rev-parse", "HEAD").decode("ascii").strip() != commit:
            raise ValueError
        candidate = _frozen_file(checkout, commit, args.candidate)
        parameters, names = run._pipeline_declaration(checkout / args.candidate, content=candidate)
        if len(parameters) != 1:
            raise ValueError
        features.require_registered(checkout, names)
    except (ValueError, OSError, subprocess.CalledProcessError, KitError):
        raise KitError("EVALUATION_CANDIDATE_NOT_FROZEN", EXIT_BUDGET,
                       "the Candidate must be one parameter set in a tracked pipeline of the dispatched kit commit") from None
    evaluator_context.require_outside_checkout(args.data_dir, args.ledger, args.out)
    try:
        if (args.frame.absolute() != checkout / "frame.yaml" or args.lock.absolute() != checkout / "data.lock.json"
                or args.out.exists() or args.out.is_symlink() or not args.out.parent.is_dir()):
            raise ValueError
        frame_bytes = _frozen_file(checkout, commit, "frame.yaml")
        data_lock = _frozen_file(checkout, commit, "data.lock.json")
        aggregate_schema = json.loads(_frozen_file(checkout, commit, AGGREGATE_SCHEMA))
        Draft202012Validator.check_schema(aggregate_schema)
        pin = _frozen_file(checkout, commit, "hypotrail.pin").decode("ascii").strip()
        hypotrail_commit = _git(args.hypotrail_checkout, "rev-parse", "HEAD").decode("ascii").strip()
        if COMMIT.fullmatch(pin) is None or pin != hypotrail_commit:
            raise ValueError
    except (ValueError, OSError, subprocess.CalledProcessError, KitError, SchemaError):
        raise KitError("EVALUATION_INPUTS_INVALID", EXIT_INVALID,
                       "the frame, data lock, aggregate schema and Hypotrail pin must match the dispatched kit commit, with private working paths") from None
    gate.require(checkout, "evaluate")
    if stops.open_stops(checkout):
        raise KitError("STOP_OPEN", EXIT_OPEN_STOP, "an open stop blocks the evaluator")
    frozen = frame.load(args.frame, content=frame_bytes)
    features.threshold(frozen)
    acceptance = frame.acceptance(frozen)
    if (acceptance.level, acceptance.lower_bound_gt, acceptance.delta_ge) != (Decimal("0.95"), Decimal("0"), Decimal("0.01")):
        raise KitError("EVALUATION_RULE_INVALID", EXIT_INVALID, "the frozen frame must carry the owner acceptance rule")
    job_run = f"https://github.com/chadlis/mlkit/actions/runs/{job_id}"
    return Inputs(frozen, acceptance, commit, candidate, data_lock, aggregate_schema, hypotrail_commit, job_run)


@contextmanager
def _private_output():
    """The evaluator calls pipeline code and tools whose stdout and stderr may include Items."""
    with open(os.devnull, "w", encoding="utf-8") as quiet:
        original = (sys.stdout, sys.stderr)
        saved = [os.dup(stream.fileno()) for stream in original]
        try:
            for stream in original:
                stream.flush()
                os.dup2(quiet.fileno(), stream.fileno())
            yield
        finally:
            for stream, fd in zip(original, saved, strict=True):
                stream.flush()
                os.dup2(fd, stream.fileno())
                os.close(fd)


def _call(scratch: Path, *args) -> dict:
    done = subprocess.run([sys.executable, "-m", "hypotrail", "--evaluator", *map(str, args), "--json"],
                          cwd=scratch, capture_output=True, check=True)
    document = json.loads(done.stdout)
    if document.get("ok") is not True:
        raise ValueError
    return document


def _declare(scratch: Path, built: Path, source: dict, report: dict, frozen: frame.Frame) -> Path:
    examples = scratch / "examples"
    workload = examples / WORKLOAD
    workload.mkdir(parents=True)
    notice = f"{source.get('citation', source['dataset_id'])}\nLicence: {source['license']}\n".encode("utf-8")
    (workload / "NOTICE").write_bytes(notice)
    build_bytes = (built / "build.json").read_bytes()
    files = {**report["files"], "build.json": {"sha256": hashlib.sha256(build_bytes).hexdigest(), "size_bytes": len(build_bytes)}}
    common = {"as_of": report["label_cutoff"], "license": source["license"], "notice": "NOTICE",
              "notice_sha256": hashlib.sha256(notice).hexdigest()}
    (workload / "data-manifest.json").write_text(json.dumps({
        "schema_version": "data-manifest/1",
        "sources": [{"dataset_id": name, **common, **metadata} for name, metadata in files.items()],
    }), encoding="utf-8")
    (workload / "workload.json").write_text(json.dumps({
        "track": "ranking", "horizon_days": frozen.horizon.days,
        "question": "Does the imported score rank likely repeat purchasers?",
        "objective": "Rank customers by repeat-purchase likelihood.", "limitations": [],
    }), encoding="utf-8")
    return examples


def _id(value) -> str:
    if type(value) is not str or UUID.fullmatch(value) is None:
        raise ValueError
    return value


def _count(value) -> int:
    if type(value) is not int or value < 0:
        raise ValueError
    return value


def _recall(assessment: dict, side: str) -> dict:
    [metric] = assessment["metrics"]
    value = metric["value"]
    if (metric["id"] != "recall_at_top_fraction"
            or value is not None and (type(value) not in (float, int) or not 0 <= value <= 1)):
        raise ValueError
    return {"name": f"recall.{side}", "value": value, "n": _count(metric["denominator"])}


def _calculate(args, inputs: Inputs, scratch: Path, verdict) -> tuple[dict, dict]:
    frozen, acceptance = inputs.frame, inputs.acceptance
    built, study, registry = scratch / "build", scratch / "study", scratch / "runs"
    pipeline = scratch / Path(args.candidate).name
    pipeline.write_bytes(inputs.candidate)
    data_lock = scratch / "data.lock.json"
    data_lock.write_bytes(inputs.data_lock)
    manifest, (control, candidate, excluded) = build.build_evaluator(
        data_lock, args.data_dir, frozen, built,
        lambda: run.launch_evaluator(frozen, built, args.workdir, registry, pipeline),
    )
    examples = _declare(scratch, built, fetch.read_lock(data_lock), manifest, frozen)
    common = ("--study", study, "--examples-dir", examples)
    made = _call(scratch, "init", "--workload", WORKLOAD, "--partition", "held_out", "--build-dir", built, *common)
    references = made["references_id"]
    observations, assessments = [], []
    for run_id in (control, candidate):
        exported = scratch / run_id
        export.export(run_id, registry, exported, held_out=True)
        imported = _call(scratch, "import", "ml", *common, "--source", exported / "scores.csv", "--mapping", exported / "mapping.json",
                         "--population", exported / "population.json", "--request-id", f"k6-{run_id}")
        observation = _id(imported["observation_set_id"])
        observations.append(observation)
        assessed = _call(scratch, "assess", *common, "--observations", observation, "--scorer", SCORER, "--references", references)
        assessments.append(_id(assessed["assessment"]["assessment_id"]))
    compared = _call(scratch, "compare", *common, "--control", assessments[0], "--candidate", assessments[1])
    comparison_id = _id(compared["comparison"]["comparison_id"])
    report = _call(scratch, "report", *common, "--out", scratch / "report.json")["report"]
    [comparison] = report["comparisons"]
    by_id = {entry["assessment_id"]: entry for entry in report["assessments"]}
    if (report["partition"] != "held_out" or len(report["assessments"]) != len(assessments) or set(by_id) != set(assessments)
            or (comparison["comparison_id"], comparison["control_assessment_id"], comparison["candidate_assessment_id"])
            != (comparison_id, *assessments)):
        raise ValueError
    control_report, candidate_report = map(by_id.__getitem__, assessments)
    interval = comparison["interval"]
    if (interval["method"], interval["unit"], interval["resamples"], comparison["delta"]["metric"]) != (
        "percentile_bootstrap", "entity", 2000, "recall_at_top_fraction",
    ):
        raise ValueError
    usable = _count(interval["usable_resamples"])
    bounds = None if interval["lower"] is None and interval["upper"] is None else (interval["lower"], interval["upper"])
    if usable > 2000 or (usable == 0) != (bounds is None):
        raise ValueError
    result = verdict(frozen, acceptance, {"control_run": control, "delta": comparison["delta"]["value"], "interval": bounds,
                                         "interval_method": "m2_paired_entity_bootstrap", "interval_level": interval["level"],
                                         "usable_resamples": usable, "omitted_dates": interval["omitted_dates"]})
    source_url = f"{SOURCE} frame_digest={frozen.digest}"
    question = (f"{RULE}: accept if the lower bound of the 95% M2 paired entity bootstrap interval exceeds 0 "
                f"and the observed recall delta over {control} is at least 0.01?")
    decision = _call(scratch, "decide", "--study", study, "--author", "proxy", "--source", source_url,
                     "--question", question, "--option", result["verdict"], "--artifact", comparison_id,
                     "--request-id", "k6-acceptance", "--read-sequence", _count(report["write_sequence"]))["decision"]
    if (decision["author"], decision["option"], decision["source"], decision["cited_ids"]) != ("proxy", result["verdict"], source_url, [comparison_id]):
        raise ValueError
    review = {"schema_version": "ranking-evaluation-review/1", "proxy_decision_id": _id(decision["decision_id"]),
              "comparison_id": comparison_id, "frame_digest": frozen.digest, "option": result["verdict"], "rule": RULE, "source": source_url,
              "delta": result["delta"], "interval": result["interval"], "usable_resamples": result["usable_resamples"],
              "omitted_dates": result["omitted_dates"]}
    counts = candidate_report["counts"]
    units, produced, failed = (_count(counts[key]) for key in ("expected", "produced", "errored"))
    if produced + failed > units:
        raise ValueError
    aggregate = {"schema_version": "kit-aggregate/1", "partition": "held_out",
                 "kit": {"repository": "chadlis/mlkit", "commit": inputs.kit_commit, "candidate": args.candidate, "frame_digest": frozen.digest},
                 "reading": {"number": 1, "allowed": 1, "job_run": inputs.job_run, "actor": "chadlis"},
                 "counts": {"units": units, "produced": produced, "failed": failed, "missing": units - produced - failed},
                 "hypotrail": {"commit": inputs.hypotrail_commit, "observation_set_ids": observations, "assessment_ids": assessments,
                               "comparison_id": comparison_id},
                 "aggregates": [_recall(control_report, "control"), _recall(candidate_report, "candidate"),
                                {"name": "recall.delta", "value": review["delta"], "interval": review["interval"]},
                                {"name": "bootstrap.usable_resamples", "value": review["usable_resamples"]},
                                {"name": "bootstrap.omitted_dates", "value": review["omitted_dates"]},
                                {"name": "training.excluded_dates", "value": excluded}],
                 "decision": None}
    return aggregate, review


def _page(aggregate: dict, review: dict) -> str:
    lines = ["# Protected ranking evaluation", "", f"Candidate `{aggregate['kit']['candidate']}`",
             f"Proxy Decision `{review['proxy_decision_id']}` recorded `{review['option']}` under `{review['rule']}`.",
             f"Source: {review['source']}", "", "| Aggregate | Value |", "|---|---|",
             *(f"| `{row['name']}` | {json.dumps(row['value'])} |" for row in aggregate["aggregates"]),
             "", f"95% paired interval: {json.dumps(review['interval'])}.", ""]
    return "\n".join(lines)


def read(args, inputs: Inputs, verdict, verify_frame) -> None:
    """Run the private phase after reservation, then publish a complete projected directory."""
    try:
        with tempfile.TemporaryDirectory(prefix="mlkit-evaluator-") as work, _private_output():
            aggregate, review = _calculate(args, inputs, Path(work), verdict)
    except (Exception, SystemExit) as error:
        if isinstance(error, KitError) and error.code in SAFE_REFUSALS:
            raise KitError(error.code, *SAFE_REFUSALS[error.code]) from None
        raise KitError("EVALUATION_CALCULATION_FAILED", EXIT_DATA, "the evaluator could not produce an aggregate report and proxy Decision") from None
    verify_frame(args.frame, inputs.frame.digest)
    try:
        aggregate_json = json.dumps(aggregate, allow_nan=False, indent=2) + "\n"
        aggregate_snapshot = json.loads(aggregate_json)
        Draft202012Validator(inputs.aggregate_schema).validate(aggregate_snapshot)
        with tempfile.TemporaryDirectory(prefix=".publication-", dir=args.out.parent) as work:
            output = Path(work) / "public"
            output.mkdir(mode=0o700)
            (output / "aggregate.json").write_text(aggregate_json, encoding="utf-8")
            (output / "aggregate.md").write_text(_page(aggregate_snapshot, review), encoding="utf-8")
            (output / "review.json").write_text(json.dumps(review, allow_nan=False, indent=2) + "\n", encoding="utf-8")
            output.rename(args.out)
    except (OSError, ValueError, ValidationError):
        raise KitError("EVALUATION_PUBLICATION_FAILED", EXIT_DATA, "the aggregate publication could not be saved") from None
