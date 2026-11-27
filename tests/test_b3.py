"""The Data and baseline stations against a synthetic training calendar."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from test_training_folds import training_twin
from twin import build, cli, run
from mlkit import run as launcher


ROOT = Path(__file__).resolve().parents[1]


def data_report(twin):
    return cli("data-report", "--frame", twin["frame"], "--build", twin["build"], "--workdir", twin["root"])


@pytest.mark.parametrize("horizon", [0, 30])
def test_the_data_report_gets_the_one_mature_training_fold_without_ids_or_current_evaluation(tmp_path, monkeypatch, horizon):
    twin = training_twin(tmp_path, negative_history=True)
    definition = twin["frame"].read_text(encoding="utf-8")
    twin["frame"].write_text(definition.replace("horizon_days: 30", f"horizon_days: {horizon}"), encoding="utf-8")
    assert build(twin)[0] == 0
    seen = []

    class RecordingReport:
        def __init__(self, table):
            seen.append(table.copy())

        def html(self):
            return "<!doctype html><html><title>Training fold</title></html>"

    monkeypatch.setitem(sys.modules, "skrub", SimpleNamespace(TableReport=RecordingReport))
    code, document = data_report(twin)
    assert code == 0, document
    [table] = seen
    assert list(table.columns) == ["as_of", "recency_days", "frequency", "monetary", "label"]
    assert table["as_of"].value_counts().to_dict() == {"2010-10-01": 2, "2010-11-01": 2, "2011-01-01": 4}
    details = document["details"]
    assert details["as_of"] == "2011-02-01"
    assert details["training_items"] == len(table) == 8
    path = Path(details["path"])
    assert path == tmp_path / "experiments" / "training-table.html"
    assert path.read_text(encoding="utf-8").startswith("<!doctype html>")
    ignored = subprocess.run(["git", "check-ignore", "experiments/training-table.html"], cwd=ROOT, capture_output=True, check=True)
    assert ignored.stdout.decode().strip() == "experiments/training-table.html"


def test_data_report_excludes_a_date_declared_both_dev_and_held_out(tmp_path, monkeypatch):
    twin = training_twin(tmp_path, negative_history=True)
    frame = twin["frame"]
    definition = frame.read_text(encoding="utf-8").replace("horizon_days: 30", "horizon_days: -31")
    frame.write_text(definition.replace("2011-04-01, last: 2011-04-01", "2011-01-01, last: 2011-01-01"), encoding="utf-8")
    assert build(twin)[0] == 0
    seen = []

    def recording_report(table):
        seen.append(set(table["as_of"]))
        return SimpleNamespace(html=lambda: "<html><title>Training fold</title></html>")

    monkeypatch.setitem(sys.modules, "skrub", SimpleNamespace(TableReport=recording_report))
    code, document = data_report(twin)
    assert code == 0, document
    assert seen == [{"2010-10-01", "2010-11-01"}]


def test_real_table_report_writes_one_standalone_html_artifact(tmp_path):
    twin = training_twin(tmp_path, negative_history=True)
    assert build(twin)[0] == 0
    code, document = data_report(twin)
    assert code == 0, document
    artifact = Path(document["details"]["path"])
    assert artifact.is_file()
    title = artifact.read_text(encoding="utf-8").lower()
    assert "<html" in title and "table report" in title


def test_data_report_refuses_an_evaluator_build_before_generating_an_artifact(tmp_path):
    twin = training_twin(tmp_path)
    assert build(twin)[0] == 0
    (twin["build"] / "references-held_out.csv").touch()
    code, document = data_report(twin)
    assert (code, document["code"]) == (9, "HELD_OUT_REFUSED")
    assert not (twin["root"] / "experiments" / "training-table.html").exists()


@pytest.mark.parametrize("filename", ["build.json", "items.csv", "features.csv", "references-dev.csv"])
@pytest.mark.parametrize("link", ["symbolic", "hard"])
def test_data_report_refuses_a_build_alias_without_opening_it(tmp_path, monkeypatch, filename, link):
    twin = training_twin(tmp_path, negative_history=True)
    assert build(twin)[0] == 0
    artifact = twin["build"] / filename
    alias_target = tmp_path / "synthetic-protected-artifact"
    alias_target.write_bytes(artifact.read_bytes())
    artifact.unlink()
    if link == "symbolic":
        artifact.symlink_to(alias_target)
    else:
        artifact.hardlink_to(alias_target)

    open_path, open_fd = Path.open, os.open

    def watch_path(path, *args, **kwargs):
        assert path != artifact, "a protected alias must not be opened"
        return open_path(path, *args, **kwargs)

    def watch_fd(path, *args, **kwargs):
        assert os.fsdecode(path) != str(artifact), "a protected alias must not be opened"
        return open_fd(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", watch_path)
    monkeypatch.setattr(os, "open", watch_fd)
    code, document = data_report(twin)
    assert (code, document["code"]) == (6, "BUILD_ARTIFACT_INVALID")
    assert not (tmp_path / "experiments" / "training-table.html").exists()


def test_data_report_parses_the_same_csv_bytes_it_verified(tmp_path, monkeypatch):
    twin = training_twin(tmp_path, negative_history=True)
    assert build(twin)[0] == 0
    checked_build = launcher._checked_build

    def replaced_after_check(*args, **kwargs):
        checked = checked_build(*args, **kwargs)
        artifact = twin["build"] / "features.csv"
        artifact.write_text("a replaced synthetic file\n", encoding="utf-8")
        return checked

    monkeypatch.setattr(launcher, "_checked_build", replaced_after_check)
    code, document = data_report(twin)
    assert code == 0, document
    assert document["details"]["training_items"] == 8


@pytest.mark.parametrize("pipeline", ["dummy.py", "logistic.py", "hist_gradient_boosting.py"])
def test_declared_baselines_fit_via_one_counted_launcher_candidate_and_never_score_training_dates(tmp_path, pipeline):
    twin = training_twin(tmp_path, negative_history=True, dev_positives=False)
    assert build(twin)[0] == 0
    code, document = run(twin, "--pipeline", ROOT / "examples" / pipeline)
    assert code == 0, document
    assert set(document["details"]["metric"]["per_date"]) == {"2011-01-01", "2011-02-01"}
    [line] = (tmp_path / "experiments" / "registry.jsonl").read_text(encoding="utf-8").splitlines()
    result = json.loads(line)
    assert result["candidates_compared"] == 1
    assert result["excluded_untrainable_dates"] == 0


def test_optional_histogram_validation_stays_off_in_the_actual_fitted_pipeline(tmp_path, monkeypatch):
    import skrub

    twin = training_twin(tmp_path, negative_history=True, dev_positives=False)
    assert build(twin)[0] == 0
    original = skrub.tabular_pipeline
    models = []

    def record(estimator):
        pipeline = original(estimator)
        models.append(pipeline)
        return pipeline

    monkeypatch.setattr(skrub, "tabular_pipeline", record)
    code, document = run(twin, "--pipeline", ROOT / "examples" / "hist_gradient_boosting.py")
    assert code == 0, document
    assert len(models) == 2
    for pipeline in models:
        estimator = pipeline.steps[-1][1]
        assert estimator.early_stopping is False
        assert estimator.random_state is not None
        assert estimator.n_iter_ == estimator.max_iter
