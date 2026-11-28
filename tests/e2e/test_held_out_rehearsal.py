"""The complete K6 path on a synthetic workbook, with the evaluator job context imitated."""

import json
import os
from pathlib import Path

import jsonschema
import pytest
import yaml

from e2e_support import ROOT, git
from mlkit.frame import load
from twin import FRAME, evaluator_cli, make_twin

ACCEPTANCE = {
    "control_run": "r-0001",
    "interval": {"method": "m2_paired_entity_bootstrap", "level": 0.95},
    "require": {"lower_bound_gt": 0, "delta_ge": 0.01},
    "on_reject": "keep_control",
}
SOURCE = "https://github.com/chadlis/hypotrail/issues/75#issuecomment-7235501369"
SCHEMA = Path("contracts/kit-aggregate-1/aggregate.schema.json")
SCORE = "0.819127349874"
PIPELINE = '''\
import os

FEATURES = ["recency_days"]
CANDIDATES = [{}]


def fit(train, params):
    assert "MLKIT_SYNTHETIC_EVALUATOR_PARENT" not in os.environ
    assert train and all(row["as_of"] < "2011-04-01" for row in train)


def score(model, rows):
    assert rows and all("label" not in row and row["as_of"] == "2011-04-01" for row in rows)
    print("synthetic-private-score", rows[0]["item_id"])
    return [0.819127349874 if row["entity_id"] == "10007" else 0.01 for row in rows]
'''


@pytest.fixture
def reading(tmp_path, request):
    checkout = tmp_path / "checkout"
    source = FRAME.replace("fraction: 0.5", "fraction: 0.1") + yaml.safe_dump({"acceptance": ACCEPTANCE})
    source += yaml.safe_dump({"leakage": {"ratio_to_ceiling": getattr(request, "param", 1.0)}})
    twin = make_twin(checkout, frame=source, synthetic_threshold=False)
    candidate = checkout / "examples" / "synthetic.py"
    candidate.parent.mkdir()
    candidate.write_text(PIPELINE, encoding="utf-8")
    (checkout / SCHEMA.parent).mkdir(parents=True)
    (checkout / SCHEMA).write_bytes((ROOT / SCHEMA).read_bytes())
    pinned = Path(os.environ.get("HYPOTRAIL_CHECKOUT", ROOT / "hypotrail")).resolve()
    (checkout / "hypotrail.pin").write_text(git(pinned, "rev-parse", "HEAD"), encoding="utf-8")
    git(checkout, "init", "--quiet")
    git(checkout, "add", "examples/synthetic.py", "frame.yaml", "data.lock.json", "questions.yaml", "features.yaml", "hypotrail.pin", SCHEMA)
    git(checkout, "commit", "--quiet", "-m", "Freeze the evaluator rehearsal inputs")
    commit = git(checkout, "rev-parse", "HEAD").strip()
    twin["data"] = twin["data"].rename(tmp_path / "workbook")
    ledger = tmp_path / "ledger"
    ledger.mkdir()
    args = ["read", "--workdir", checkout, "--frame", twin["frame"], "--lock", twin["lock"], "--data-dir", twin["data"],
            "--hypotrail-checkout", pinned, "--candidate", "examples/synthetic.py", "--ledger", ledger]
    return twin, args, commit, candidate


def test_evaluator_reports_an_aggregate_and_proxy_then_refuses_a_second_reading(reading, tmp_path):
    twin, args, commit, _ = reading
    public = tmp_path / "public"
    run = evaluator_cli(
        *args, "--out", public,
        env={"GITHUB_SHA": commit, "MLKIT_SYNTHETIC_EVALUATOR_PARENT": "synthetic parent process marker"},
    )
    assert run.returncode == 0, (run.returncode, run.stderr)
    assert {file.name for file in public.iterdir()} == {"aggregate.json", "aggregate.md", "review.json"}
    aggregate = json.loads((public / "aggregate.json").read_text(encoding="utf-8"))
    schema = json.loads((ROOT / SCHEMA).read_bytes())
    jsonschema.Draft202012Validator(schema).validate(aggregate)
    assert (aggregate["kit"]["commit"], aggregate["kit"]["candidate"], aggregate["partition"]) == (commit, "examples/synthetic.py", "held_out")
    assert aggregate["counts"]["units"] == 7
    assert aggregate["reading"]["allowed"] == aggregate["reading"]["number"] == 1
    assert aggregate["hypotrail"]["comparison_id"]
    assert len(aggregate["hypotrail"]["assessment_ids"]) == 2
    projection = json.loads((public / "review.json").read_text(encoding="utf-8"))
    assert projection["proxy_decision_id"]
    assert projection["comparison_id"] == aggregate["hypotrail"]["comparison_id"]
    assert (projection["rule"], projection["option"], projection["delta"], projection["interval"]) == (
        "mlkit-ranking-acceptance@1", "keep_control", 0, [0, 0],
    )
    assert projection["source"] == f"{SOURCE} frame_digest={load(twin['frame']).digest}"
    report = run.stdout + run.stderr + "".join(file.read_text(encoding="utf-8") for file in public.iterdir())
    identifiers = tuple(10000 + index for index in range(1, 8))
    needles = tuple(f"{identifier}@2011-04-01" for identifier in identifiers) + tuple(f'"{identifier}"' for identifier in identifiers)
    for forbidden in (*needles, "synthetic-private-score", SCORE, '"entity_id"', '"label"', "--author human"):
        assert forbidden not in report

    # A second invocation keeps the project ledger, with its inputs and its publication path independent.
    twin["data"].rename(tmp_path / "workbook-unavailable")
    replay = evaluator_cli(*args, "--out", public, env={"GITHUB_SHA": commit})
    assert replay.returncode == 8 and replay.stderr.startswith("EVALUATION_READING_SPENT:")
    second = tmp_path / "second"
    refused = evaluator_cli(*args, "--out", second, env={"GITHUB_SHA": commit})
    assert refused.returncode == 8 and refused.stderr.startswith("EVALUATION_READING_SPENT:")
    assert not second.exists()


def test_held_out_read_locally_exits_9_before_data_or_publication(reading, tmp_path):
    _, args, _, _ = reading
    public = tmp_path / "local-public"
    args[args.index("--lock") + 1] = tmp_path / "missing-lock"
    run = evaluator_cli(*args, "--out", public, job=False)
    assert run.returncode == 9 and run.stderr.startswith("HELD_OUT_REFUSED:")
    assert not public.exists()


def test_evaluator_rejects_a_candidate_changed_after_its_frozen_commit(reading, tmp_path):
    _, args, commit, candidate = reading
    candidate.write_text(PIPELINE + "\nraise RuntimeError('not frozen')\n", encoding="utf-8")
    public = tmp_path / "changed-candidate"
    run = evaluator_cli(*args, "--out", public, env={"GITHUB_SHA": commit})
    assert run.returncode == 8 and run.stderr.startswith("EVALUATION_CANDIDATE_NOT_FROZEN:")
    assert not public.exists()


def test_evaluator_preflight_keeps_the_project_reading_and_publication_unused(reading, tmp_path):
    _, args, commit, _ = reading
    public = tmp_path / "unpublished"
    ledger = args[args.index("--ledger") + 1]
    verified = evaluator_cli("verify", *args[1:], "--out", public, env={"GITHUB_SHA": commit})
    assert verified.returncode == 0, (verified.returncode, verified.stderr)
    assert not list(ledger.iterdir())
    assert not public.exists()


@pytest.mark.parametrize("reading", [0.0], indirect=True)
def test_evaluator_reports_a_redacted_leakage_refusal_and_keeps_the_reservation(reading, tmp_path):
    _, args, commit, _ = reading
    public = tmp_path / "public"
    refused = evaluator_cli(*args, "--out", public, env={"GITHUB_SHA": commit})
    assert refused.returncode == 4
    assert refused.stderr.startswith("FEATURE_LEAKAGE_REFUSED:")
    assert refused.stdout == "" and not public.exists()
    # A failed screening after reservation stays spent.
    second = evaluator_cli(*args, "--out", public, env={"GITHUB_SHA": commit})
    assert second.returncode == 8 and second.stderr.startswith("EVALUATION_READING_SPENT:")
