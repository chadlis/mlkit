"""Aggregate development diagnostics for the launcher’s already-fitted baseline."""

import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from pandas import DataFrame

from mlkit.errors import EXIT_INVALID, KitError
from mlkit.frame import Frame
from mlkit.run import recall_at_top


def _scoped_windows(frame: Frame, rows: list[dict], labels: list[int], scores: list[float], fitted: dict) -> dict:
    protected = set(frame.held_out)
    dev = {day.isoformat(): day for day in frame.dev if day not in protected}
    training = {day.isoformat(): day for day in (*frame.training_only, *frame.dev) if day not in protected}
    grouped = defaultdict(list)
    for row, label, score in zip(rows, labels, scores, strict=True):
        grouped[row["as_of"]].append((row, label, score))
    if not grouped or grouped.keys() != fitted.keys() or any(day not in dev for day in grouped):
        raise KitError("DEV_DIAGNOSTICS_SCOPE", EXIT_INVALID, "diagnostics require the scored development windows")
    for as_of, (_, dates) in fitted.items():
        current = dev[as_of]
        if any(day not in training or training[day] >= current or training[day] + frame.horizon > current for day in dates):
            raise KitError("DEV_DIAGNOSTICS_SCOPE", EXIT_INVALID, "a diagnostic window overlaps its fit or another forbidden window")
    return grouped


def _positive_probabilities(model, data) -> list[float]:
    predict = getattr(model, "predict_proba", None)
    if not callable(predict) or list(getattr(model, "classes_", ())) != [0, 1]:
        raise KitError("DEV_DIAGNOSTICS_UNAVAILABLE", EXIT_INVALID, "diagnostics require a fitted binary classifier")
    return predict(data)[:, 1].tolist()


def _checked_predictions(model, entries: list[tuple[dict, int, float]],
                         names: tuple[str, ...], run_id: str) -> tuple[DataFrame, list[float]]:
    table = DataFrame([row for row, _, _ in entries], columns=list(names))
    counted_scores = [score for _, _, score in entries]
    if _positive_probabilities(model, table) != counted_scores:
        raise KitError("DEV_DIAGNOSTICS_SCORE_MISMATCH", EXIT_INVALID,
                       "diagnostics require the counted scores to match the fitted positive-class probabilities",
                       {"run_id": run_id})
    return table, counted_scores


def _window(model, as_of: str, entries: list[tuple[dict, int, float]], checked: tuple[DataFrame, list[float]],
            names: tuple[str, ...], fraction: float) -> dict:
    from sklearn.calibration import calibration_curve
    from sklearn.inspection import partial_dependence, permutation_importance

    table, probability = checked
    labels = [label for _, label, _ in entries]
    item_ids = [row["item_id"] for row, _, _ in entries]

    def recall(estimator, values, outcomes):
        scores = _positive_probabilities(estimator, values)
        value, _ = recall_at_top(((as_of, item_id, score, label)
                                  for item_id, score, label in zip(item_ids, scores, outcomes, strict=True)), fraction)
        return value

    importance = None
    if any(labels):
        scores = permutation_importance(model, table, labels, scoring=recall, random_state=0, n_jobs=1)
        importance = {name: {"mean": float(mean), "std": float(std)}
                      for name, mean, std in zip(names, scores.importances_mean, scores.importances_std, strict=True)}

    dependence = {}
    # The numeric grid perturbs predictors with fractional values even for integral columns.
    dependence_table = table.astype(float)
    for index, name in enumerate(names):
        values = partial_dependence(model, dependence_table, [index], method="brute", response_method="predict_proba", grid_resolution=10)
        dependence[name] = {"grid": values.grid_values[0].tolist(), "mean_probability": values.average[0].tolist()}

    observed, predicted = calibration_curve(labels, probability, n_bins=10, pos_label=1)
    return {"as_of": as_of, "items": len(entries), "permutation_importance": importance,
            "partial_dependence": dependence,
            "calibration": {"mean_probability": predicted.tolist(), "observed_positive_fraction": observed.tolist()}}


def write(workdir: Path, run_id: str, frame: Frame, names: tuple[str, ...], rows: list[dict], labels: list[int],
          scores: list[float], fitted: dict) -> Path:
    grouped = _scoped_windows(frame, rows, labels, scores, fitted)
    path = workdir / "experiments" / "diagnostics" / f"{run_id}.json"
    try:
        checked = {day: _checked_predictions(fitted[day][0], entries, names, run_id) for day, entries in grouped.items()}
        windows = [_window(fitted[day][0], day, grouped[day], checked[day], names, frame.fraction) for day in sorted(grouped)]
        report = {"schema_version": "mlkit-dev-diagnostics/1", "run_id": run_id, "frame_digest": frame.digest, "windows": windows}
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as folder:
            temporary = Path(folder) / path.name
            temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            temporary.replace(path)
    except (OSError, TypeError, ValueError):
        raise KitError("DEV_DIAGNOSTICS_FAILED", EXIT_INVALID, "could not produce diagnostics for the recorded baseline",
                       {"run_id": run_id}) from None
    return path
