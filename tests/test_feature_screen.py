"""The pre-fit feature gate on synthetic dev Items only."""

import csv
import json

import pytest

from mlkit import decisions, frame
from twin import FRAME, build, make_twin, run, sha256


def prepared_twin(tmp_path, threshold=None):
    synthetic_frame = FRAME if threshold is None else FRAME + f"\nleakage: {{threshold: {threshold}}}\n"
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


def plant_label_as_a_feature(twin):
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
                row["monetary"] = labels[row["item_id"]]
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
    code, printed = run(twin, "--pipeline", candidate)
    assert (code, printed["code"]) == (4, expected)
    assert not marker.exists()
    [line] = [json.loads(value) for value in (twin["root"] / "experiments/registry.jsonl").read_text().splitlines()]
    assert (line["status"], line["code"]) == ("refused", expected)
    assert not (twin["root"] / "preds").exists()


def test_an_unregistered_feature_is_refused_before_pipeline_import(tmp_path):
    assert_refusal(prepared_twin(tmp_path), "invented", "FEATURE_UNREGISTERED")


def test_missing_owner_threshold_refuses_before_pipeline_import(tmp_path):
    assert_refusal(prepared_twin(tmp_path), "monetary", "LEAKAGE_THRESHOLD_MISSING")


def test_an_alone_predictive_feature_is_refused_before_pipeline_import(tmp_path):
    twin = prepared_twin(tmp_path, threshold=0.49)
    plant_label_as_a_feature(twin)
    assert_refusal(twin, "monetary", "FEATURE_LEAKAGE_REFUSED")


@pytest.mark.parametrize("binding", ["other frame", "other build", "exact"])
def test_written_acknowledgement_must_cover_the_feature_frame_and_build(tmp_path, monkeypatch, binding):
    twin = prepared_twin(tmp_path, threshold=0.49)
    plant_label_as_a_feature(twin)
    frame_digest = "another-frame" if binding == "other frame" else frame.load(twin["frame"]).digest
    report = json.loads((twin["build"] / "build.json").read_text(encoding="utf-8"))
    build_digest = "another-build" if binding == "other build" else frame.digest_of(report)
    monkeypatch.setattr(decisions, "lines", lambda _: [{
        "id": "test-only",
        "mark": "HUMAN",
        "question": f"Acknowledge leakage screen for monetary in frame {frame_digest} and build {build_digest}?",
        "option": "acknowledge",
        "words": "Test-only acknowledgement.",
        "source": {},
    }])
    if binding != "exact":
        assert_refusal(twin, "monetary", "FEATURE_LEAKAGE_REFUSED")
    else:
        candidate, marker = pipeline(twin, "monetary")
        code, printed = run(twin, "--pipeline", candidate)
        assert code == 0 or (code, printed["code"]) == (3, "TOO_GOOD")
        assert marker.exists()
