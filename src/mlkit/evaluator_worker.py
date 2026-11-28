"""Container-side execution of a Candidate. The parent accepts only a finite score vector."""

import base64
import datetime as dt
import json
import os
import sys
import tempfile
from pathlib import Path

from mlkit import features, run


def main() -> None:
    request = json.load(sys.stdin)
    outcome = os.dup(sys.stdout.fileno())
    with open(os.devnull, "wb") as sink:
        os.dup2(sink.fileno(), sys.stdout.fileno())
        os.dup2(sink.fileno(), sys.stderr.fileno())
    with tempfile.TemporaryDirectory(prefix="mlkit-candidate-") as scratch:
        candidate = Path(scratch) / Path(request["candidate"]).name
        candidate.write_bytes(base64.b64decode(request["source"], validate=True))
        declaration, names = run._pipeline_declaration(candidate)
        if len(declaration) != 1 or names != tuple(request["names"]):
            raise ValueError
        module = run._load_pipeline(candidate)
        if (getattr(module, "CANDIDATES", [{}]) != declaration
                or tuple(getattr(module, "FEATURES", features.BUILD_FEATURES)) != names):
            raise ValueError
        examples = [(dt.date.fromisoformat(day), row, label) for day, row, label in request["examples"]]
        horizon = dt.timedelta(days=request["horizon_days"])
        scores = run._pipeline_scores(module, declaration[0], request["rows"], examples, horizon)
    with os.fdopen(outcome, "w", encoding="ascii") as output:
        json.dump(list(map(float, scores)), output, allow_nan=False, separators=(",", ":"))


if __name__ == "__main__":
    main()
