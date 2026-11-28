"""Exercise the evaluator with synthetic aggregate inputs behind an imitated job boundary."""

import json
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path
from threading import Event

import pytest
import yaml

from mlkit import evaluator, frame
from mlkit.errors import KitError
from twin import FRAME, OPEN_GATE

ROOT = Path(__file__).resolve().parents[1]
ACCEPTANCE = {
    "control_run": "r-0001",
    "interval": {"method": "m2_paired_entity_bootstrap", "level": 0.95},
    "require": {"lower_bound_gt": 0, "delta_ge": 0.01},
    "on_reject": "keep_control",
}
PROTECTED = ("rehearsal-item-A7", "0.1234567890123", "synthetic reference unavailable to publication")


@pytest.fixture
def imitation(tmp_path):
    checkout = tmp_path / "checkout"
    ledger = tmp_path / "project-ledger"
    checkout.mkdir()
    ledger.mkdir()
    rule = checkout / "frame.yaml"
    rule.write_text(FRAME + yaml.safe_dump({"acceptance": ACCEPTANCE}), encoding="utf-8")
    (checkout / "questions.yaml").write_text(OPEN_GATE, encoding="utf-8")
    return checkout, rule, ledger


def aggregate(delta, interval, usable):
    return {
        "control_run": "r-0001", "delta": delta, "interval": interval,
        "interval_method": "m2_paired_entity_bootstrap", "interval_level": 0.95,
        "usable_resamples": usable, "omitted_dates": 2,
        "private": {"item_id": PROTECTED[0], "score": PROTECTED[1], "reference": PROTECTED[2]},
    }


def test_acceptance_reads_the_committed_frame():
    rule = frame.acceptance(frame.load(ROOT / "frame.yaml"))
    assert (rule.control_run, rule.method, rule.level, rule.lower_bound_gt, rule.delta_ge, rule.on_reject) == (
        "r-0001", "m2_paired_entity_bootstrap", Decimal("0.95"), Decimal("0"), Decimal("0.01"), "keep_control",
    )


@pytest.mark.parametrize(("delta", "bounds", "usable", "expected"), [
    (0.01, [0.001, 0.08], 1000, "accepted"),
    (0.05, [0, 0.08], 1000, "keep_control"),
    (0.009, [0.001, 0.08], 1000, "keep_control"),
    (0.05, None, 0, "keep_control"),
])
def test_rehearse_the_bounded_job_and_publish_aggregate_only(imitation, tmp_path, delta, bounds, usable, expected):
    checkout, source, ledger = imitation
    private = tmp_path / "job-input.json"
    private.write_text(json.dumps(aggregate(delta, bounds, usable)), encoding="utf-8")
    published = tmp_path / "publication"
    def read_aggregate(frozen, rule):
        assert json.loads((ledger / "reading.json").read_text(encoding="utf-8"))["frame_digest"] == frozen.digest
        assert (rule.control_run, rule.method) == ("r-0001", "m2_paired_entity_bootstrap")
        return json.loads(private.read_text(encoding="utf-8"))

    report = evaluator.adjudicate(checkout, source, ledger, published, read_aggregate)
    assert list(published.iterdir()) == [report]
    text = report.read_text(encoding="utf-8")
    assert all(needle not in text for needle in PROTECTED)
    assert json.loads(text) == {
        "control_run": "r-0001", "frame_digest": frame.load(source).digest, "verdict": expected,
        "delta": delta, "interval": bounds, "usable_resamples": usable, "omitted_dates": 2,
    }

    # A new runner receives the same project ledger and a fresh checkout and output path.
    rerun = tmp_path / "second-checkout"
    rerun.mkdir()
    (rerun / "questions.yaml").write_text(OPEN_GATE, encoding="utf-8")
    with pytest.raises(KitError) as refused:
        evaluator.adjudicate(rerun, source, ledger, tmp_path / "second-publication",
                             lambda *_: pytest.fail("the second runner entered the protected phase"))
    assert (refused.value.exit, refused.value.code) == (8, "EVALUATION_READING_SPENT")
    assert not (tmp_path / "second-publication").exists()


def test_a_changed_frame_digest_is_refused_after_reserving_and_before_publication(imitation, tmp_path):
    checkout, source, ledger = imitation
    published = tmp_path / "publication"
    def replace_rule(frozen, rule):
        assert (ledger / "reading.json").is_file()
        source.write_text(source.read_text(encoding="utf-8").replace("delta_ge: 0.01", "delta_ge: 0.02"), encoding="utf-8")
        assert frame.load(source).digest != frozen.digest
        return aggregate(0.015, [0.001, 0.05], 1000)

    with pytest.raises(KitError) as refused:
        evaluator.adjudicate(checkout, source, ledger, published, replace_rule)
    assert (refused.value.exit, refused.value.code) == (2, "EVALUATION_FRAME_CHANGED")
    assert not published.exists()


def test_a_failure_after_reservation_still_spends_the_reading(imitation, tmp_path):
    checkout, source, ledger = imitation
    def failed_read(*_):
        raise KitError("SYNTHETIC_JOB_FAILURE", 6, "the imitated job failed")

    with pytest.raises(KitError, match="the imitated job failed"):
        evaluator.adjudicate(checkout, source, ledger, tmp_path / "first", failed_read)
    with pytest.raises(KitError) as refused:
        evaluator.adjudicate(checkout, source, ledger, tmp_path / "second",
                             lambda *_: pytest.fail("the failed job's reading was reused"))
    assert (refused.value.exit, refused.value.code) == (8, "EVALUATION_READING_SPENT")


def test_a_concurrent_runner_cannot_enter_the_private_phase(imitation, tmp_path):
    checkout, source, ledger = imitation
    entered, finish = Event(), Event()

    def first_read(*_):
        entered.set()
        assert finish.wait(5)
        return aggregate(0.05, [0.001, 0.08], 1000)

    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(evaluator.adjudicate, checkout, source, ledger, tmp_path / "first", first_read)
        try:
            assert entered.wait(5)
            with pytest.raises(KitError) as refused:
                evaluator.adjudicate(checkout, source, ledger, tmp_path / "second",
                                     lambda *_: pytest.fail("two jobs entered the private phase"))
            assert (refused.value.exit, refused.value.code) == (8, "EVALUATION_READING_SPENT")
        finally:
            finish.set()
        assert first.result().is_file()


@pytest.mark.parametrize(("field", "value"), [("interval_method", "wrong"), ("interval_level", 0.9)])
def test_an_aggregate_must_match_the_framed_interval(imitation, tmp_path, field, value):
    checkout, source, ledger = imitation
    report = {**aggregate(0.05, [0.001, 0.08], 1000), field: value}
    publication = tmp_path / "publication"
    with pytest.raises(KitError) as refused:
        evaluator.adjudicate(checkout, source, ledger, publication, lambda *_: report)
    assert (refused.value.exit, refused.value.code) == (6, "EVALUATION_AGGREGATE_INVALID")
    assert not publication.exists()
