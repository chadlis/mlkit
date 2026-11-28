"""Exercise the evaluator with synthetic aggregate inputs behind an imitated job boundary."""

import json
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from decimal import Decimal
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest
import yaml

from mlkit import evaluator, evaluator_job, frame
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


def test_evaluator_refuses_to_publish_an_aggregate_outside_the_frozen_schema(tmp_path, monkeypatch):
    schema = json.loads((ROOT / "contracts/kit-aggregate-1/aggregate.schema.json").read_bytes())
    result = {"kit": {"candidate": "examples/synthetic.py"}, "aggregates": []}
    receipt = {"proxy_decision_id": "test", "option": "keep_control", "rule": "test", "source": "test", "interval": None}
    monkeypatch.setattr(evaluator_job, "_calculate", lambda *args: (result, receipt))
    monkeypatch.setattr(evaluator_job, "_private_output", nullcontext)
    output = tmp_path / "publish"
    args = SimpleNamespace(frame=tmp_path / "frame.yaml", out=output)
    inputs = SimpleNamespace(frame=SimpleNamespace(digest="frozen"), aggregate_schema=schema)
    with pytest.raises(KitError) as refusal:
        evaluator_job.read(args, inputs, None, lambda *args: None)
    assert refusal.value.code == "EVALUATION_PUBLICATION_FAILED"
    assert not output.exists()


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


def test_a_formatting_only_frame_edit_keeps_its_reserved_digest(imitation, tmp_path):
    checkout, source, ledger = imitation

    def reformat(*_):
        text = source.read_text(encoding="utf-8")
        source.write_text(text.replace("horizon_days: 30", "horizon_days:    30  # synthetic horizon"), encoding="utf-8")
        return aggregate(0.05, [0.001, 0.08], 1000)

    verdict = evaluator.adjudicate(checkout, source, ledger, tmp_path / "publication", reformat)
    report = json.loads(verdict.read_text(encoding="utf-8"))
    assert (report["verdict"], report["frame_digest"]) == ("accepted", frame.load(source).digest)


@pytest.mark.parametrize("content", [
    b"\xff",
    FRAME.replace("horizon_days: 30", "horizon_days: 99999999999999999999").encode(),
    (FRAME + "cyclic: &cycle {again: *cycle}\n").encode(),
], ids=["non_utf8", "overflow", "recursive_yaml"])
def test_an_unreadable_frame_after_reservation_is_refused_as_changed(imitation, tmp_path, content):
    checkout, source, ledger = imitation
    publication = tmp_path / "publication"

    def break_frame(*_):
        assert (ledger / "reading.json").is_file()
        source.write_bytes(content)
        return aggregate(0.05, [0.001, 0.08], 1000)

    with pytest.raises(KitError) as refused:
        evaluator.adjudicate(checkout, source, ledger, publication, break_frame)
    assert (refused.value.exit, refused.value.code) == (2, "EVALUATION_FRAME_CHANGED")
    assert not publication.exists()


@pytest.mark.parametrize("kit_error", [True, False])
def test_a_failure_after_reservation_is_private_and_still_spends_the_reading(imitation, tmp_path, kit_error):
    checkout, source, ledger = imitation
    publication = tmp_path / "first"

    def failed_read(*_):
        if kit_error:
            raise KitError("SYNTHETIC_JOB_FAILURE", 6, PROTECTED[0], {"reference": PROTECTED[2]})
        raise RuntimeError(PROTECTED[1])

    with pytest.raises(KitError) as failed:
        evaluator.adjudicate(checkout, source, ledger, publication, failed_read)
    error = failed.value
    assert (error.exit, error.code, error.message, error.details) == (
        6, "EVALUATION_CALCULATION_FAILED", "the evaluator could not produce an aggregate report", {},
    )
    assert all(needle not in "".join(traceback.format_exception(error)) for needle in PROTECTED)
    assert not publication.exists()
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


def test_a_malformed_aggregate_cannot_publish_private_text(imitation, tmp_path):
    checkout, source, ledger = imitation
    publication = tmp_path / "publication"

    class PrivateReport(dict):
        def __getitem__(self, key):
            raise RuntimeError(PROTECTED[0])

    with pytest.raises(KitError) as refused:
        evaluator.adjudicate(checkout, source, ledger, publication, lambda *_: PrivateReport())
    assert (refused.value.exit, refused.value.code) == (6, "EVALUATION_AGGREGATE_INVALID")
    assert all(needle not in "".join(traceback.format_exception(refused.value)) for needle in PROTECTED)
    assert not publication.exists()


@pytest.mark.parametrize("replacement", [-0.2, PROTECTED[2]], ids=["numeric_drift", "private_text"])
def test_publication_uses_the_validated_snapshot_when_an_interval_alias_changes(imitation, tmp_path, monkeypatch, replacement):
    checkout, source, ledger = imitation
    interval = [0.001, 0.08]
    evidence = aggregate(0.04, interval, 1000)
    evidence["private"]["interval_alias"] = interval
    load = frame.load
    calculated = False

    def calculate(*_):
        nonlocal calculated
        calculated = True
        return evidence

    def recheck(path):
        current = load(path)
        if calculated:
            evidence["private"]["interval_alias"][0] = replacement
            evidence["delta"] = replacement
        return current

    monkeypatch.setattr(frame, "load", recheck)
    verdict = evaluator.adjudicate(checkout, source, ledger, tmp_path / "publication", calculate)
    assert interval[0] == replacement
    text = verdict.read_text(encoding="utf-8")
    result = json.loads(text)
    assert (result["verdict"], result["delta"], result["interval"]) == ("accepted", 0.04, [0.001, 0.08])
    assert all(needle not in text for needle in PROTECTED)


def test_a_numeric_tuple_is_a_valid_interval(imitation, tmp_path):
    checkout, source, ledger = imitation
    report = aggregate(0.04, (0.001, 0.08), 1000)
    verdict = evaluator.adjudicate(checkout, source, ledger, tmp_path / "publication", lambda *_: report)
    result = json.loads(verdict.read_text(encoding="utf-8"))
    assert (result["verdict"], result["interval"]) == ("accepted", [0.001, 0.08])


def test_an_interrupted_write_leaves_no_publishable_verdict(imitation, tmp_path, monkeypatch):
    checkout, source, ledger = imitation
    publication = tmp_path / "publication"
    real_write = Path.write_text

    def interrupted(path, text, *args, **kwargs):
        if path.name == "verdict.json":
            real_write(path, text[:12], *args, **kwargs)
            raise OSError(PROTECTED[2])
        return real_write(path, text, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", interrupted)
    with pytest.raises(KitError) as refused:
        evaluator.adjudicate(checkout, source, ledger, publication,
                             lambda *_: aggregate(0.05, [0.001, 0.08], 1000))
    assert (refused.value.exit, refused.value.code) == (6, "EVALUATION_PUBLICATION_FAILED")
    assert all(needle not in "".join(traceback.format_exception(refused.value)) for needle in PROTECTED)
    assert not publication.exists() or not list(publication.iterdir())
