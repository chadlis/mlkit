"""The logistic-regression baseline for the kit launcher."""

from sklearn.linear_model import LogisticRegression

from mlkit.baselines import fit_classifier, score_classifier


FEATURES = ["recency_days", "frequency", "monetary"]
CANDIDATES = [{"max_iter": 1000}]
DEV_DIAGNOSTICS = True


def fit(train, params):
    return fit_classifier(LogisticRegression(max_iter=params["max_iter"]), train, FEATURES)


def score(model, rows):
    return score_classifier(model, rows, FEATURES)
