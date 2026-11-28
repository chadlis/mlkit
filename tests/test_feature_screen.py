"""The pre-fit feature gate on synthetic dev Items only."""

import csv
import json
from types import SimpleNamespace

import pytest

from mlkit import build as builder
from mlkit import decisions, evaluator_job, features, frame, run as launcher
from mlkit.errors import KitError
from twin import EVALUATOR_JOB, FRAME, build, make_twin, run, sha256


def prepared_twin(tmp_path, ratio=None):
    synthetic_frame = FRAME if ratio is None else FRAME + f"\nleakage: {{ratio_to_ceiling: {ratio}}}\n"
    twin = make_twin(tmp_path, frame=synthetic_frame, synthetic_threshold=False)
    assert build(twin)[0] == 0
    return twin


def pipeline(twin, feature):
    path = twin["root"] / "candidate.py"
    marker = path.with_suffix(".imported")
    path.write_text(
        f"from pathlib import Path\n"
        f"Path({str(marker)!r}).touch()\n"
        f"FEATURES = [{feature!r}]\n"
        "def fit(train, params):\n"
        "    assert all('frequency' not in row for row in train)\n"
        "    return None\n"
        "def score(model, rows):\n"
        "    assert all('frequency' not in row for row in rows)\n"
        f"    return [row[{feature!r}] for row in rows]\n",
        encoding="utf-8",
    )
    return path, marker


def plant_label_as_a_feature(twin, feature="monetary"):
    with (twin["build"] / "references-dev.csv").open(encoding="utf-8", newline="") as stream:
        labels = {row["item_id"]: row["label"] for row in csv.DictReader(stream)}
    features = twin["build"] / "features.csv"
    with features.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    with features.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0].keys())
        writer.writeheader()
        for row in rows:
            if row["item_id"] in labels:
                row[feature] = labels[row["item_id"]]
            writer.writerow(row)
    manifest = twin["build"] / "build.json"
    report = json.loads(manifest.read_text(encoding="utf-8"))
    entry = report["kit_files"]["features.csv"]
    if isinstance(entry, dict):
        entry.update(sha256=sha256(features), size_bytes=features.stat().st_size)
    else:
        report["kit_files"]["features.csv"] = sha256(features)
    manifest.write_text(json.dumps(report), encoding="utf-8")


def assert_refusal(twin, feature, expected):
    candidate, marker = pipeline(twin, feature)
    assert_run_refused(twin, expected, "--pipeline", candidate)
    assert not marker.exists()


def assert_run_refused(twin, expected, *args):
    code, printed = run(twin, *args)
    assert (code, printed["code"]) == (4, expected)
    [line] = [json.loads(value) for value in (twin["root"] / "experiments/registry.jsonl").read_text().splitlines()]
    assert (line["status"], line["code"]) == ("refused", expected)
    assert not (twin["root"] / "preds").exists()


def test_an_unregistered_feature_is_refused_before_pipeline_import(tmp_path):
    assert_refusal(prepared_twin(tmp_path), "invented", "FEATURE_UNREGISTERED")


def test_missing_owner_threshold_refuses_before_pipeline_import(tmp_path):
    assert_refusal(prepared_twin(tmp_path), "monetary", "LEAKAGE_THRESHOLD_MISSING")


def test_an_alone_predictive_feature_is_refused_before_pipeline_import(tmp_path):
    twin = prepared_twin(tmp_path, ratio=0.49)
    plant_label_as_a_feature(twin)
    assert_refusal(twin, "monetary", "FEATURE_LEAKAGE_REFUSED")


def test_evaluator_screens_development_before_building_held_out_references_or_importing_candidate(tmp_path, monkeypatch):
    twin = prepared_twin(tmp_path, ratio=0.0)
    candidate, imported = pipeline(twin, "monetary")
    scratch = tmp_path / "evaluator"
    scratch.mkdir()
    for name, value in EVALUATOR_JOB.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("MLKIT_PROCESS", "evaluator")
    args = SimpleNamespace(candidate="examples/candidate.py", data_dir=twin["data"], workdir=tmp_path)
    inputs = SimpleNamespace(frame=frame.load(twin["frame"]), acceptance=None, data_lock=twin["lock"].read_bytes(),
                             candidate=candidate.read_bytes())
    panel = builder.panel
    write = builder._write_csv

    def check_panel(purchases, framed, held_out):
        if held_out:
            pytest.fail("the Reference calculation must follow the development screen", pytrace=False)
        return panel(purchases, framed, held_out)

    def check_write(path, columns, rows):
        assert path.name != "references-held_out.csv"
        return write(path, columns, rows)

    monkeypatch.setattr(builder, "panel", check_panel)
    monkeypatch.setattr(builder, "_write_csv", check_write)
    with pytest.raises(KitError, match="reaches the leakage threshold") as refusal:
        evaluator_job._calculate(args, inputs, scratch, None)
    assert (refusal.value.code, refusal.value.exit) == ("FEATURE_LEAKAGE_REFUSED", 4)
    assert not imported.exists()


def test_the_owner_policy_reads_the_ratio_to_the_ceiling():
    configured = SimpleNamespace(values={"leakage": {"ratio_to_ceiling": 0.95}})
    assert features.threshold(configured) == 0.95


@pytest.mark.parametrize("policy", [
    {"threshold": 0.95},
    {"threshold": 0.95, "ratio_to_ceiling": 0.95},
    {"ratio_to_ceiling": True},
    {"ratio_to_ceiling": 1.01},
    {"ratio_to_ceiling": -0.01},
    {"ratio_to_ceiling": float("nan")},
    {"ratio_to_ceiling": "0.95"},
])
def test_old_absolute_or_invalid_leakage_policies_are_refused(policy):
    configured = SimpleNamespace(values={"leakage": policy})
    with pytest.raises(KitError) as error:
        features.threshold(configured)
    assert error.value.code == "LEAKAGE_THRESHOLD_INVALID"


def feature_rows(labels_by_date):
    rows, labels = [], []
    for as_of, current_labels in labels_by_date:
        for rank, label in enumerate(current_labels):
            rows.append({"item_id": f"{as_of}-{rank}", "as_of": as_of, "monetary": -rank})
            labels.append(label)
    return rows, labels


@pytest.mark.parametrize(("top_positives", "refused"), [(18, False), (19, True)])
def test_the_leakage_ratio_refuses_at_its_boundary(tmp_path, top_positives, refused):
    # With forty positives and twenty selected Items, the ceiling is one half.
    top = [1] * top_positives + [0] * (20 - top_positives)
    remainder = [1] * (40 - top_positives) + [0] * (20 + top_positives)
    rows, labels = feature_rows([("d", top + remainder)])
    configured = SimpleNamespace(fraction=0.25, digest="fixture-frame")
    if refused:
        with pytest.raises(KitError) as error:
            launcher._screen_features(tmp_path, configured, rows, labels, ("monetary",), 0.95, "fixture-build")
        assert error.value.code == "FEATURE_LEAKAGE_REFUSED"
    else:
        launcher._screen_features(tmp_path, configured, rows, labels, ("monetary",), 0.95, "fixture-build")


def test_the_leakage_ratio_uses_the_mean_of_date_ceilings(tmp_path):
    # Pooling the dates would put this feature over the limit. The mean of their ceilings keeps it under.
    rows, labels = feature_rows([("first", [1] * 40), ("second", [1] * 9 + [0, 1] + [0] * 9)])
    configured = SimpleNamespace(fraction=0.5, digest="fixture-frame")
    launcher._screen_features(tmp_path, configured, rows, labels, ("monetary",), 0.95, "fixture-build")


@pytest.mark.parametrize("flags", [(), ("--null",)], ids=["normal", "null"])
def test_reference_refuses_a_missing_owner_threshold(tmp_path, flags):
    assert_run_refused(prepared_twin(tmp_path), "LEAKAGE_THRESHOLD_MISSING", "--reference", *flags)


@pytest.mark.parametrize("flags", [(), ("--null",)], ids=["normal", "null"])
def test_reference_screens_recency_against_the_original_dev_labels(tmp_path, flags):
    twin = prepared_twin(tmp_path, ratio=0.49)
    plant_label_as_a_feature(twin, "recency_days")
    assert_run_refused(twin, "FEATURE_LEAKAGE_REFUSED", "--reference", *flags)


@pytest.mark.parametrize("binding", ["other frame", "other build", "incomplete", "exact"])
def test_written_acknowledgement_must_cover_the_feature_frame_and_build(tmp_path, monkeypatch, binding):
    twin = prepared_twin(tmp_path, ratio=0.49)
    plant_label_as_a_feature(twin)
    frame_digest = "another-frame" if binding == "other frame" else frame.load(twin["frame"]).digest
    report = json.loads((twin["build"] / "build.json").read_text(encoding="utf-8"))
    build_digest = "another-build" if binding == "other build" else frame.digest_of(report)
    acknowledgement = {
        "schema_version": decisions.SCHEMA_VERSION,
        "id": "K-0001",
        "time": "2026-01-01T00:00:00Z",
        "mark": "HUMAN",
        "question": f"Acknowledge leakage screen for monetary in frame {frame_digest} and build {build_digest}?",
        "option": "acknowledge",
        "words": "Test-only acknowledgement.",
        "source": {"pull_request": f"https://github.com/example/fixture/pull/1@{'a' * 40}"},
        "by": "cli",
    }
    if binding == "incomplete":
        acknowledgement.pop("schema_version")
    monkeypatch.setattr(decisions, "lines", lambda _: [acknowledgement])
    if binding != "exact":
        assert_refusal(twin, "monetary", "FEATURE_LEAKAGE_REFUSED")
    else:
        candidate, marker = pipeline(twin, "monetary")
        code, printed = run(twin, "--pipeline", candidate)
        assert code == 0 or (code, printed["code"]) == (3, "TOO_GOOD")
        assert marker.exists()
