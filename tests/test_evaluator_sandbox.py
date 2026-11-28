"""The protected Candidate transport uses only typed inputs and bounded numeric scores."""

import datetime as dt

import pytest

from mlkit.errors import KitError


@pytest.mark.parametrize("payload", [b"[true]", b"[NaN]", b"[\"0.5\"]", b"[0.5, 0.8]", b"unexpected output"])
def test_rejects_results_outside_the_score_vector(payload):
    from mlkit.evaluator_sandbox import _scores

    with pytest.raises(KitError) as error:
        _scores(payload, 1)
    assert error.value.exit == 6
    assert "unexpected output" not in error.value.message


def test_scoring_sends_only_the_declared_row_fields(tmp_path, monkeypatch):
    from mlkit import evaluator_sandbox

    candidate = tmp_path / "candidate.py"
    candidate.write_text("CANDIDATES = [{}]\n")
    monkeypatch.setenv("MLKIT_EVALUATOR_WORKER_IMAGE", "sha256:" + "a" * 64)
    date = dt.date(2011, 1, 1)
    row = {"item_id": "synthetic", "entity_id": "test", "as_of": date.isoformat(), "frequency": 1}
    rows = [dict(row, label=0, extra="discard")]
    examples = [(date, dict(row, label=0, extra="discard"), 1)]

    def worker(image, payload):
        assert image == "sha256:" + "a" * 64
        assert payload["rows"] == [row]
        assert payload["examples"] == [[date.isoformat(), row, 1]]
        return b"[0.5]"

    monkeypatch.setattr(evaluator_sandbox, "_run_worker", worker)
    result = evaluator_sandbox.score(candidate, [{}], ("frequency",), rows, examples, dt.timedelta(days=30))
    assert result == [0.5]


def test_missing_immutable_worker_image_refuses_without_executing_candidate(tmp_path, monkeypatch):
    from mlkit import evaluator_sandbox

    monkeypatch.setenv("MLKIT_EVALUATOR_WORKER_IMAGE", "mutable:latest")
    with pytest.raises(KitError) as error:
        evaluator_sandbox.score(tmp_path / "absent.py", [{}], (), [], [], dt.timedelta(days=30))
    assert error.value.exit == 6
