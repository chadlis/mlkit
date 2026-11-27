"""A second pipeline for the end-to-end test: the dev positive rate of the Items with as many past invoices, learnt on the
dates whose labels have closed, with the more recent purchase ranked first between equal rates.

A pipeline holds `CANDIDATES` (a literal list of parameter sets, read without running the module, so the launcher counts
each against the budget before any of its code runs), `fit(train, params)` and `score(model, rows)`. `train` holds rows with their features and `label`; `rows` holds the same features without it."""

CANDIDATES = [{"cap": 10}]
FEATURES = ["frequency", "recency_days"]


def _bucket(row, cap):
    return min(row["frequency"], cap)


def fit(train, params):
    counts = {}
    for row in train:
        seen, positives = counts.get(_bucket(row, params["cap"]), (0, 0))
        counts[_bucket(row, params["cap"])] = (seen + 1, positives + row["label"])
    return {"cap": params["cap"], "rates": {bucket: positives / seen for bucket, (seen, positives) in counts.items()}}


def score(model, rows):
    return [model["rates"].get(_bucket(row, model["cap"]), 0.0) - row["recency_days"] / 1e6 for row in rows]
