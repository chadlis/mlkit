"""Round-four training and evaluation use separate roles on a synthetic twin."""

import csv
import datetime as dt
import json

import pytest

from mlkit import frame
from mlkit.errors import KitError
from twin import FRAME, Line, T, build, export, make_twin, run, sha256


TRAINING = """\
training:
  only_dates: [2010-10-01, 2010-11-01]
  report_date: 2011-02-01
  exclude_untrainable_dates: true
"""


def training_twin(root, *, negative_history=False):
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
    return make_twin(root, [("Purchases", lines)], FRAME + TRAINING)


def table(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_the_committed_frame_declares_training_dates_outside_evaluation_and_one_report_date():
    from pathlib import Path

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


def test_one_class_exclusion_is_shared_by_reference_pipeline_and_exports(tmp_path):
    twin = training_twin(tmp_path)
    assert build(twin)[0] == 0
    pipeline = tmp_path / "pipeline.py"
    pipeline.write_text(
        """\
FEATURES = ["recency_days"]

def fit(train, params):
    assert {row["label"] for row in train} == {0, 1}
    assert {row["as_of"] for row in train} == {"2010-10-01", "2010-11-01", "2011-01-01"}
    return None

def score(model, rows):
    assert {row["as_of"] for row in rows} == {"2011-02-01"}
    assert all("label" not in row for row in rows)
    return [row["recency_days"] for row in rows]
""", encoding="utf-8",
    )
    for method in (("--reference",), ("--pipeline", pipeline)):
        code, document = run(twin, *method)
        assert code == 0, document
        details = document["details"]
        assert details["excluded_untrainable_dates"] == 1
        assert set(details["metric"]["per_date"]) == {"2011-02-01"}
        assert export(twin, details["run_id"])[0] == 0
        assert {row["item_id"].split("@")[1] for row in table(twin["export"] / "scores.csv")} == {"2011-02-01"}
    lines = (tmp_path / "experiments" / "registry.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["excluded_untrainable_dates"] for line in lines] == [1, 1]


def test_a_changed_training_file_is_refused_before_any_fit(tmp_path):
    twin = training_twin(tmp_path)
    assert build(twin)[0] == 0
    path = twin["build"] / "training.csv"
    path.write_text("changed\n", encoding="utf-8")
    code, document = run(twin, "--reference")
    assert (code, document["code"]) == (6, "BUILD_DIGEST_MISMATCH")
