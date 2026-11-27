"""Dev diagnostics use only the already-fitted baseline and its scored development rows."""

import builtins
import json
from pathlib import Path

import pytest

from mlkit import baselines, run as launcher
from test_training_folds import training_twin
from twin import build, run


ROOT = Path(__file__).resolve().parents[1]
DUMMY = ROOT / "examples" / "dummy.py"
DEV = ["2011-01-01", "2011-02-01", "2011-03-01", "2011-04-01"]


@pytest.fixture
def dev_twin(tmp_path):
    twin = training_twin(tmp_path, negative_history=True, wider=True)
    assert build(twin)[0] == 0
    return twin


def test_opt_in_diagnostics_reuse_a_single_counted_baseline_fit_per_dev_date(dev_twin, monkeypatch):
    fit_classifier = baselines.fit_classifier
    fits = []

    def counted(estimator, rows, names):
        fits.append({row["as_of"] for row in rows})
        return fit_classifier(estimator, rows, names)

    monkeypatch.setattr(baselines, "fit_classifier", counted)
    code, printed = run(dev_twin, "--pipeline", DUMMY, "--dev-diagnostics")
    assert code == 0, printed
    details = printed["details"]
    path = Path(details["dev_diagnostics"])
    assert path == dev_twin["root"] / "experiments" / "diagnostics" / "r-0001.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["schema_version"] == "mlkit-dev-diagnostics/1"
    assert report["run_id"] == details["run_id"]
    assert [window["as_of"] for window in report["windows"]] == DEV
    assert len(fits) == len(DEV)
    assert all(all(earlier < date for earlier in fit) for date, fit in zip(DEV, fits, strict=True))
    first, second, *_ = report["windows"]
    assert first["permutation_importance"] is not None
    assert second["permutation_importance"] is None
    for window in report["windows"]:
        assert set(window) == {"as_of", "items", "permutation_importance", "partial_dependence", "calibration"}
        assert set(window["partial_dependence"]) == {"recency_days", "frequency", "monetary"}
        assert window["calibration"]["mean_probability"]
    rendered = json.dumps(report)
    assert all(f"{customer}@" not in rendered for customer in ("10001", "10002", "10003", "10004"))
    [entry] = launcher.registry_lines(dev_twin["root"])
    assert entry["candidates_compared"] == 1 and entry["status"] == "counted"


@pytest.mark.parametrize("example", ["logistic.py", "hist_gradient_boosting.py"])
def test_other_shipped_baseline_probabilities_align_with_their_counted_scores(tmp_path, example):
    twin = training_twin(tmp_path, negative_history=True, dev_positives=False)
    assert build(twin)[0] == 0
    code, printed = run(twin, "--pipeline", ROOT / "examples" / example, "--dev-diagnostics")
    assert code == 0, printed
    report = json.loads(Path(printed["details"]["dev_diagnostics"]).read_text(encoding="utf-8"))
    assert [window["as_of"] for window in report["windows"]] == ["2011-01-01", "2011-02-01"]


def test_default_pipeline_never_imports_or_runs_diagnostics(dev_twin, monkeypatch):
    saved = builtins.__import__

    def watched(name, globals=None, locals=None, fromlist=(), level=0):
        assert name != "mlkit.diagnostics" and (name != "mlkit" or "diagnostics" not in (fromlist or ()))
        return saved(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", watched)
    code, document = run(dev_twin, "--pipeline", DUMMY)
    assert code == 0, document
    assert "dev_diagnostics" not in document["details"]
    assert not (dev_twin["root"] / "experiments" / "diagnostics").exists()


def test_late_score_mismatch_refuses_before_any_diagnostic_and_keeps_the_counted_run(dev_twin, monkeypatch):
    import sklearn.calibration
    import sklearn.inspection

    pipeline = dev_twin["root"] / "inverted.py"
    source = DUMMY.read_text(encoding="utf-8")
    call = "    return score_classifier(model, rows, FEATURES)"
    assert source.count(call) == 1
    pipeline.write_text(source.replace(call, """\
    probability = score_classifier(model, rows, FEATURES)
    if rows[0]["as_of"] == "2011-04-01":
        return [1.0 - value for value in probability]
    return probability"""), encoding="utf-8")

    def unexpected(*args, **kwargs):
        pytest.fail("a diagnostic ran before the scores of all windows were checked")

    monkeypatch.setattr(sklearn.calibration, "calibration_curve", unexpected)
    monkeypatch.setattr(sklearn.inspection, "permutation_importance", unexpected)
    monkeypatch.setattr(sklearn.inspection, "partial_dependence", unexpected)
    code, printed = run(dev_twin, "--pipeline", pipeline, "--dev-diagnostics")
    assert (code, printed["code"], printed["details"]) == (2, "DEV_DIAGNOSTICS_SCORE_MISMATCH", {"run_id": "r-0001"})
    [entry] = launcher.registry_lines(dev_twin["root"])
    assert entry["status"] == "counted" and entry["candidates_compared"] == 1
    assert (dev_twin["root"] / entry["preds"]).is_file()
    assert not (dev_twin["root"] / "experiments" / "diagnostics").exists()


@pytest.mark.parametrize("args", [
    ("--reference",),
    ("--pipeline", ROOT / "examples" / "second.py"),
    ("--pipeline", DUMMY, "--null"),
])
def test_diagnostics_are_available_only_for_one_counted_compatible_classifier(dev_twin, args):
    code, printed = run(dev_twin, *args, "--dev-diagnostics")
    assert (code, printed["code"]) == (2, "DEV_DIAGNOSTICS_UNAVAILABLE")
    assert not (dev_twin["root"] / "preds").exists()


@pytest.mark.parametrize("invalid_scope", ["training", "protected-date"])
def test_diagnostics_refuse_training_and_protected_date_inputs_before_inspection(dev_twin, monkeypatch, invalid_scope):
    import sklearn.calibration
    import sklearn.inspection

    pipeline_scores = launcher._pipeline_scores

    def corrupted(*args, **kwargs):
        scores = pipeline_scores(*args, **kwargs)
        fitted = kwargs["fitted"]
        first = min(fitted)
        model, training_dates = fitted[first]
        if invalid_scope == "training":
            fitted[first] = model, training_dates | {first}
        else:
            fitted["2011-05-01"] = fitted.pop(first)
        return scores

    def refused_call(*args, **kwargs):
        pytest.fail("diagnostic code consumed an out-of-scope window")

    monkeypatch.setattr(launcher, "_pipeline_scores", corrupted)
    monkeypatch.setattr(sklearn.calibration, "calibration_curve", refused_call)
    monkeypatch.setattr(sklearn.inspection, "permutation_importance", refused_call)
    monkeypatch.setattr(sklearn.inspection, "partial_dependence", refused_call)
    code, printed = run(dev_twin, "--pipeline", DUMMY, "--dev-diagnostics")
    assert (code, printed["code"]) == (2, "DEV_DIAGNOSTICS_SCOPE")
    assert not (dev_twin["root"] / "experiments" / "diagnostics").exists()
    [entry] = launcher.registry_lines(dev_twin["root"])
    assert entry["candidates_compared"] == 1


def test_diagnostics_refuse_an_evaluator_build_before_fitting(dev_twin, monkeypatch):
    (dev_twin["build"] / "references-held_out.csv").touch()

    def unexpected_fit(*args, **kwargs):
        pytest.fail("the evaluator build entered training")

    monkeypatch.setattr(baselines, "fit_classifier", unexpected_fit)
    code, printed = run(dev_twin, "--pipeline", DUMMY, "--dev-diagnostics")
    assert (code, printed["code"]) == (9, "HELD_OUT_REFUSED")


def test_diagnostics_refuse_an_overlapping_frame_before_touching_the_build(tmp_path, monkeypatch):
    twin = training_twin(tmp_path, negative_history=True)
    frame = twin["frame"]
    definition = frame.read_text(encoding="utf-8").replace("horizon_days: 30", "horizon_days: -31")
    frame.write_text(definition.replace("2011-04-01, last: 2011-04-01", "2011-01-01, last: 2011-01-01"), encoding="utf-8")
    assert build(twin)[0] == 0

    def unexpected_build(*args, **kwargs):
        pytest.fail("the overlapping frame reached the build reader")

    monkeypatch.setattr(launcher, "_checked_build", unexpected_build)
    code, printed = run(twin, "--pipeline", DUMMY, "--dev-diagnostics")
    assert (code, printed["code"]) == (2, "DEV_DIAGNOSTICS_SCOPE")


def test_diagnostic_failure_keeps_the_counted_baseline_and_writes_no_partial_artifact(dev_twin, monkeypatch):
    import sklearn.calibration

    def failed_curve(*args, **kwargs):
        raise ValueError("synthetic calibration failure")

    monkeypatch.setattr(sklearn.calibration, "calibration_curve", failed_curve)
    code, printed = run(dev_twin, "--pipeline", DUMMY, "--dev-diagnostics")
    assert (code, printed["code"]) == (2, "DEV_DIAGNOSTICS_FAILED")
    assert printed["details"]["run_id"] == "r-0001"
    [entry] = launcher.registry_lines(dev_twin["root"])
    assert entry["status"] == "counted" and entry["candidates_compared"] == 1
    assert not (dev_twin["root"] / "experiments" / "diagnostics" / "r-0001.json").exists()
