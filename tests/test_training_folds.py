"""Round-four training and evaluation use separate roles on a synthetic twin."""

import csv
import datetime as dt
import json
import os
from pathlib import Path

import pytest

from mlkit import frame, run as launcher
from mlkit.errors import KitError
from twin import FRAME, Line, T, build, export, make_twin, run, sha256


TRAINING = """\
training:
  only_dates: [2010-10-01, 2010-11-01]
  report_date: 2011-02-01
  exclude_untrainable_dates: true
"""


def training_twin(root, *, negative_history=False, wider=False, dev_positives=True):
    lines = [
        Line("500001", "10001", T("2010-09-25 10:00"), quantity=2, price=3.0),
        Line("500002", "10001", T("2010-10-15 10:00")),
        Line("500003", "10001", T("2010-11-15 10:00")),
        Line("500004", "10002", T("2010-11-01 00:00")),
        Line("500005", "10003", T("2010-12-01 10:00")),
        Line("500006", "10001", T("2011-01-10 10:00")),
        Line("500007", None, T("2011-05-15 18:00")),
    ]
    if negative_history:
        lines.append(Line("500008", "10004", T("2010-09-20 10:00")))
    if not dev_positives:
        lines = [line for line in lines if line.invoice != "500006"]
    frame_text, training = FRAME, TRAINING
    if wider:
        frame_text = (FRAME.replace("2011-05-16", "2011-06-16")
                      .replace("last: 2011-02-01", "last: 2011-04-01")
                      .replace("2011-04-01, last: 2011-04-01", "2011-05-01, last: 2011-05-01"))
        training = TRAINING.replace("report_date: 2011-02-01", "report_date: 2011-04-01")
        lines = [line for line in lines if line.invoice != "500006"] + [
            Line("500009", "10003", T("2011-01-15 10:00")),
            Line("500010", "10004", T("2011-01-12 10:00")),
            Line("500011", None, T("2011-06-15 18:00")),
        ]
    return make_twin(root, [("Purchases", lines)], frame_text + training)


def table(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_the_committed_frame_declares_training_dates_outside_evaluation_and_one_report_date():
    selected = frame.load(Path(__file__).resolve().parents[1] / "frame.yaml")
    assert [day.isoformat() for day in selected.training_only] == ["2010-01-01", "2010-02-01", "2010-03-01"]
    assert not set(selected.training_only) & set(selected.as_of)
    assert selected.training_report_date == selected.dev[-1] == dt.date(2011, 3, 1)
    assert selected.exclude_untrainable_dates


@pytest.mark.parametrize("training",
                         [TRAINING.replace("2010-11-01", "2011-01-01"),
                          TRAINING.replace("2010-11-01", "2010-10-01"),
                          TRAINING.replace("report_date: 2011-02-01", "report_date: 2011-04-01"),
                          TRAINING.replace("exclude_untrainable_dates: true", "exclude_untrainable_dates: false")])
def test_invalid_training_declarations_are_refused(tmp_path, training):
    path = tmp_path / "frame.yaml"
    path.write_text(FRAME + training, encoding="utf-8")
    with pytest.raises(KitError) as error:
        frame.load(path)
    assert error.value.code == "FRAME_INVALID"


def test_early_training_uses_the_same_strict_features_and_labels_but_stays_out_of_ranking_files(tmp_path):
    twin = training_twin(tmp_path, negative_history=True)
    assert build(twin)[0] == 0
    out = twin["build"]
    training = {row["item_id"]: row for row in table(out / "training.csv")}
    assert training["10001@2010-10-01"] == {
        "item_id": "10001@2010-10-01", "entity_id": "10001", "as_of": "2010-10-01",
        "recency_days": "6", "frequency": "1", "monetary": "6.00", "label": "1",
    }
    assert training["10004@2010-10-01"]["label"] == "0"
    assert set(training) == {
        "10001@2010-10-01", "10004@2010-10-01", "10001@2010-11-01", "10004@2010-11-01",
    }
    for name in ("items.csv", "features.csv", "references-dev.csv"):
        assert not set(training) & {row["item_id"] for row in table(out / name)}
    report = json.loads((out / "build.json").read_text(encoding="utf-8"))
    assert set(report["files"]) == {"items.csv", "references-dev.csv"}
    assert report["kit_files"]["training.csv"] == {
        "sha256": sha256(out / "training.csv"), "size_bytes": (out / "training.csv").stat().st_size,
    }


def test_a_later_one_class_exclusion_is_shared_by_reference_pipeline_and_exports(tmp_path, monkeypatch):
    twin = training_twin(tmp_path, negative_history=True, wider=True)
    assert build(twin)[0] == 0
    select = launcher._training_fold

    def one_class_later(examples, at, horizon):
        fold = select(examples, at, horizon)
        if at == dt.date(2011, 4, 1):
            # An accumulating fold naturally keeps both classes. Inject a later one-class fold to exercise its shared fallback.
            return ((row, label) for row, label in fold if label == 1)
        return fold

    monkeypatch.setattr(launcher, "_training_fold", one_class_later)
    pipeline = tmp_path / "pipeline.py"
    pipeline.write_text(
        """\
FEATURES = ["recency_days"]

def fit(train, params):
    assert {row["label"] for row in train} == {0, 1}
    return max(row["as_of"] for row in train)

def score(model, rows):
    dates = {row["as_of"] for row in rows}
    assert len(dates) == 1 and model < min(dates)
    assert all("label" not in row for row in rows)
    return [row["recency_days"] for row in rows]
""", encoding="utf-8",
    )
    expected = {"2011-01-01", "2011-02-01", "2011-03-01"}
    for method in (("--reference",), ("--pipeline", pipeline)):
        code, document = run(twin, *method)
        assert code == 0, document
        details = document["details"]
        assert details["excluded_untrainable_dates"] == 1
        assert set(details["metric"]["per_date"]) == expected
        assert export(twin, details["run_id"])[0] == 0
        assert {row["item_id"].split("@")[1] for row in table(twin["export"] / "scores.csv")} == expected
    lines = (tmp_path / "experiments" / "registry.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["excluded_untrainable_dates"] for line in lines] == [1, 1]


def test_initial_scoring_refuses_when_the_required_fold_has_only_one_class(tmp_path):
    twin = training_twin(tmp_path)
    assert build(twin)[0] == 0
    code, document = run(twin, "--reference")
    assert (code, document["code"]) == (2, "INITIAL_TRAINING_UNAVAILABLE")
    assert document["details"]["untrainable_initial_dates"] == ["2011-01-01"]
    assert not (tmp_path / "preds").exists()


def test_a_changed_training_file_is_refused_before_any_fit(tmp_path):
    twin = training_twin(tmp_path)
    assert build(twin)[0] == 0
    path = twin["build"] / "training.csv"
    path.write_text("changed\n", encoding="utf-8")
    code, document = run(twin, "--reference")
    assert (code, document["code"]) == (6, "BUILD_DIGEST_MISMATCH")


@pytest.mark.parametrize("kind", ["symlink", "hardlink", "directory"])
def test_the_launcher_refuses_a_training_alias_before_any_hash_or_read(tmp_path, monkeypatch, kind):
    twin = training_twin(tmp_path, negative_history=True)
    assert build(twin)[0] == 0
    artifact = twin["build"] / "training.csv"
    protected_fixture = tmp_path / "protected-synthetic.csv"
    protected_fixture.write_bytes(artifact.read_bytes())
    artifact.unlink()
    if kind == "symlink":
        artifact.symlink_to(protected_fixture)
    elif kind == "hardlink":
        artifact.hardlink_to(protected_fixture)
    else:
        artifact.mkdir()

    digest = launcher._sha256
    real_open = os.open

    def watched(path):
        assert path != artifact, "training aliases must be refused before a digest reads them"
        return digest(path)

    def watched_open(path, flags, *args, **kwargs):
        assert os.fsdecode(path) != str(artifact), "a training alias must not be opened"
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(launcher, "_sha256", watched)
    monkeypatch.setattr(os, "open", watched_open)
    code, document = run(twin, "--reference")
    assert (code, document["code"]) == (6, "TRAINING_ARTIFACT_INVALID")


@pytest.mark.parametrize("kind", ["symlink", "hardlink"])
def test_build_refuses_training_links_without_changing_the_target(tmp_path, kind):
    twin = training_twin(tmp_path)
    out = twin["build"]
    out.mkdir()
    protected_fixture = tmp_path / "protected-synthetic.csv"
    protected_fixture.write_text("synthetic sentinel\n", encoding="utf-8")
    if kind == "symlink":
        (out / "training.csv").symlink_to(protected_fixture)
    else:
        (out / "training.csv").hardlink_to(protected_fixture)
    code, document = build(twin)
    assert protected_fixture.read_text(encoding="utf-8") == "synthetic sentinel\n"
    assert (code, document["code"]) == (6, "TRAINING_ARTIFACT_INVALID")


def test_a_training_file_swapped_for_a_fifo_is_opened_nonblocking_and_refused(tmp_path, monkeypatch):
    twin = training_twin(tmp_path, negative_history=True)
    assert build(twin)[0] == 0
    artifact = twin["build"] / "training.csv"
    real_open = os.open

    def swapped(path, flags, *args, **kwargs):
        if os.fsdecode(path) == str(artifact):
            assert flags & os.O_NONBLOCK
            artifact.unlink()
            os.mkfifo(artifact)
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", swapped)
    code, document = run(twin, "--reference")
    assert (code, document["code"]) == (6, "TRAINING_ARTIFACT_INVALID")


def test_a_training_inode_gaining_a_second_link_during_open_is_refused(tmp_path, monkeypatch):
    twin = training_twin(tmp_path, negative_history=True)
    assert build(twin)[0] == 0
    artifact = twin["build"] / "training.csv"
    real_open = os.open

    def linked(path, flags, *args, **kwargs):
        if os.fsdecode(path) == str(artifact):
            (tmp_path / "synthetic-alias.csv").hardlink_to(artifact)
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", linked)
    code, document = run(twin, "--reference")
    assert (code, document["code"]) == (6, "TRAINING_ARTIFACT_INVALID")


@pytest.mark.parametrize(("kind", "expected"), [
    ("stale", (2, "FRAME_CHANGED")),
    ("public", (6, "TRAINING_BUILD_INVALID")),
    ("undeclared", (6, "TRAINING_BUILD_INVALID")),
    ("./training.csv", (6, "BUILD_FILE_NAME_INVALID")),
    ("nested/../training.csv", (6, "BUILD_FILE_NAME_INVALID")),
    ("C:training.csv", (6, "BUILD_FILE_NAME_INVALID")),
    ("TRAINING.CSV", (6, "BUILD_FILE_NAME_INVALID")),
    ("training.csv.", (6, "BUILD_FILE_NAME_INVALID")),
])
def test_the_launcher_checks_training_metadata_before_reading_the_artifact(tmp_path, monkeypatch, kind, expected):
    twin = make_twin(tmp_path) if kind == "undeclared" else training_twin(tmp_path, negative_history=True)
    assert build(twin)[0] == 0
    artifact = twin["build"] / "training.csv"
    manifest = twin["build"] / "build.json"
    if kind == "stale":
        text = twin["frame"].read_text(encoding="utf-8")
        twin["frame"].write_text(text.replace("2010-10-01", "2010-09-01"), encoding="utf-8")
    else:
        report = json.loads(manifest.read_text(encoding="utf-8"))
        if kind == "public":
            report["files"]["training.csv"] = report["kit_files"].pop("training.csv")
        elif kind == "undeclared":
            artifact.write_text("synthetic unframed bytes\n", encoding="utf-8")
            report["kit_files"]["training.csv"] = {
                "sha256": sha256(artifact), "size_bytes": artifact.stat().st_size,
            }
        else:
            (twin["build"] / "nested").mkdir()
            report["files"][kind] = report["kit_files"]["training.csv"]
        manifest.write_text(json.dumps(report), encoding="utf-8")
    real_open = os.open
    digest = launcher._sha256

    def watched_digest(path):
        assert os.path.normpath(path) != str(artifact), "training aliases must not be hashed"
        return digest(path)

    def watched(path, flags, *args, **kwargs):
        assert os.path.normpath(os.fsdecode(path)) != str(artifact), "training metadata must be validated before opening the artifact"
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(launcher, "_sha256", watched_digest)
    monkeypatch.setattr(os, "open", watched)
    code, document = run(twin, "--reference")
    assert (code, document["code"]) == expected
