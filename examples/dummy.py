"""A fitted positive-class prior baseline for the kit launcher."""

from sklearn.dummy import DummyClassifier

from mlkit.baselines import fit_classifier, score_classifier


FEATURES = ["recency_days", "frequency", "monetary"]
CANDIDATES = [{}]
DEV_DIAGNOSTICS = True


def fit(train, params):
    return fit_classifier(DummyClassifier(strategy="prior"), train, FEATURES)


def score(model, rows):
    return score_classifier(model, rows, FEATURES)
