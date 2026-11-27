"""A fixed-capacity boosted-tree baseline with no random inner validation split."""

from sklearn.ensemble import HistGradientBoostingClassifier

from mlkit.baselines import fit_classifier, score_classifier


FEATURES = ["recency_days", "frequency", "monetary"]
CANDIDATES = [{"max_iter": 100, "random_state": 0}]
DEV_DIAGNOSTICS = True


def fit(train, params):
    estimator = HistGradientBoostingClassifier(early_stopping=False, max_iter=params["max_iter"], random_state=params["random_state"])
    return fit_classifier(estimator, train, FEATURES)


def score(model, rows):
    return score_classifier(model, rows, FEATURES)
