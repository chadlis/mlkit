"""The end-to-end tests expect one failure only: Hypotrail refusing the `online_retail_ii` Workload as unknown. Any other `hypotrail` failure is a real failure. Offline; no Hypotrail is run."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "e2e"))

import e2e_support  # noqa: E402


def raised_by(monkeypatch, code, printed):
    monkeypatch.setattr(e2e_support, "hypotrail_raw", lambda *args: (code, printed))
    try:
        e2e_support.hypotrail("data", "verify", "--workload", "online_retail_ii")
    except Exception as error:  # the class is what the test checks
        return type(error)
    return None


def unknown(workload):
    return {"ok": False, "error": {"code": "UNKNOWN_WORKLOAD", "details": {"workload": workload, "known": ["bike_day", "chinook"]}}}


def test_only_unknown_workload_for_online_retail_ii_is_the_expected_failure(monkeypatch):
    assert raised_by(monkeypatch, 2, unknown("online_retail_ii")) is e2e_support.HypotrailNotReady


@pytest.mark.parametrize(("code", "printed"), [
    (2, unknown("bike_day")),
    (2, {"ok": False, "error": {"code": "USAGE", "details": {}}}),  # a wrong flag
    (3, {"ok": False, "error": {"code": "DATASET_DIGEST_MISMATCH", "details": {"workload": "online_retail_ii"}}}),
    (1, {"ok": False, "stdout": "", "stderr": "Traceback"}),
])
def test_any_other_hypotrail_failure_fails_the_end_to_end_test(monkeypatch, code, printed):
    assert raised_by(monkeypatch, code, printed) is AssertionError


def test_hypotrail_failure_reports_the_status_without_subprocess_output(monkeypatch):
    token = "synthetic-private-payload"
    reply = {"ok": False, "error": {"code": "VERIFY_FAILED", "details": {"token": token}}, "stderr": token}
    monkeypatch.setattr(e2e_support, "hypotrail_raw", lambda *args: (3, reply))

    with pytest.raises(AssertionError, match="VERIFY_FAILED") as failure:
        e2e_support.hypotrail("data", "verify", "--workload", "online_retail_ii")

    assert token not in str(failure.value)


def test_pending_evaluation_does_not_skip_a_development_end_to_end_test(monkeypatch):
    class Result:
        returncode = 7
        stdout = '{"message":"evaluation is blocked","details":{"open":["run","export"]}}'

    monkeypatch.setattr(e2e_support, "kit_raw", lambda *args, **kwargs: Result())
    assert e2e_support.gate_closed(Path(".")) == ""
