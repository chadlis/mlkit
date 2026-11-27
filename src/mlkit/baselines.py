"""Tabular classification adapters for the counted baseline examples."""

from pandas import DataFrame
import skrub


def fit_classifier(estimator, training: list[dict], names: list[str]):
    return skrub.tabular_pipeline(estimator).fit(DataFrame(training, columns=names), [row["label"] for row in training])


def score_classifier(model, rows: list[dict], names: list[str]) -> list[float]:
    probabilities = model.predict_proba(DataFrame(rows, columns=names))
    return [float(value) for value in probabilities[:, 1]]
