"""The builder on a synthetic twin with planted cases (`tests/twin.py`). Offline; no model call."""

import csv
import io
import json
from pathlib import Path

import jsonschema
import pytest

from twin import Line, T, build, evaluator_build, evaluator_cli, make_twin, sha256


def table(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def by_item(rows):
    return {row["item_id"]: row for row in rows}


def test_a_label_counts_only_purchases_inside_as_of_to_as_of_plus_horizon(twin):
    assert build(twin)[0] == 0
    labels = {row["item_id"]: row["label"] for row in table(twin["build"] / "references-dev.csv")}
    assert labels["10001@2011-01-01"] == "1"  # a purchase at the as-of date itself
    assert labels["10003@2011-01-01"] == "1"  # the last second of the window
    assert labels["10002@2011-01-01"] == "0"  # a purchase at as_of + horizon exactly
    assert labels["10004@2011-01-01"] == "0"  # a cancellation and a line of negative quantity
    assert labels["10001@2011-02-01"] == "0"


def test_a_feature_never_uses_a_line_at_or_after_its_as_of_date(twin):
    assert build(twin)[0] == 0
    features = by_item(table(twin["build"] / "features.csv"))
    # The line of 10001 at 2011-01-01 00:00 (5 x 100.0) is in no feature of 2011-01-01.
    assert features["10001@2011-01-01"] == {"item_id": "10001@2011-01-01", "recency_days": "17", "frequency": "1", "monetary": "6.00"}
    assert features["10001@2011-02-01"] == {"item_id": "10001@2011-02-01", "recency_days": "31", "frequency": "2", "monetary": "506.00"}
    # 10005 buys first on 2011-01-15: no Item at 2011-01-01.
    assert "10005@2011-01-01" not in features and "10005@2011-02-01" in features


def test_a_first_purchase_at_midnight_makes_a_customer_eligible_only_for_later_dates(tmp_path):
    twin = make_twin(tmp_path, [("Purchases", [
        Line("500001", "10001", T("2011-01-01 00:00")),
        Line("500002", "10002", T("2010-12-31 23:59:59")),
        Line("500003", None, T("2011-05-15 18:00")),
    ])])
    assert build(twin)[0] == 0
    dev = table(twin["build"] / "references-dev.csv")
    assert {row["item_id"] for row in dev} == {
        "10002@2011-01-01", "10001@2011-02-01", "10002@2011-02-01",
    }


@pytest.mark.parametrize(("invoice", "quantity"), [("C500001", 1), ("500001", 0), ("500001", -1)])
def test_earlier_lines_that_are_not_purchases_do_not_make_a_customer_eligible(tmp_path, invoice, quantity):
    twin = make_twin(tmp_path, [("Purchases", [
        Line(invoice, "10001", T("2010-12-01 12:00"), quantity=quantity),
        Line("500002", "10002", T("2010-12-31 23:59:59")),
        Line("500003", "10001", T("2011-01-15 12:00")),
        Line("500004", None, T("2011-05-15 18:00")),
    ])])
    assert build(twin)[0] == 0
    dev = table(twin["build"] / "references-dev.csv")
    assert {row["item_id"] for row in dev} == {
        "10002@2011-01-01", "10001@2011-02-01", "10002@2011-02-01",
    }


def test_the_declared_cleaning_rules_drop_lines_without_a_customer_and_the_repeated_sheet_overlap(twin):
    assert build(twin)[0] == 0
    items = by_item(table(twin["build"] / "items.csv"))
    assert all(item["entity_id"] != "" for item in items.values())
    features = by_item(table(twin["build"] / "features.csv"))
    assert features["10006@2011-02-01"]["frequency"] == "1" and features["10006@2011-02-01"]["monetary"] == "7.00"
    rules = json.loads((twin["build"] / "build.json").read_text(encoding="utf-8"))["rules"]
    assert [rule["name"] for rule in rules] == ["drop-sheet-overlap", "drop-no-customer", "purchase-is-non-cancelled-positive-quantity"]


def test_an_item_past_the_cutoff_is_immature_has_no_partition_and_is_in_no_references_file(twin):
    assert build(twin)[0] == 0
    assert evaluator_build(twin, twin["root"] / "job").returncode == 0
    items = table(twin["build"] / "items.csv")
    immature = {row["item_id"] for row in items if row["mature"] == "false"}
    assert {row["as_of"] for row in items if row["mature"] == "false"} == {"2011-05-01", "2011-06-01"}
    assert all(row["partition"] == "" for row in items if row["mature"] == "false")
    referenced = {row["item_id"] for row in table(twin["build"] / "references-dev.csv")}
    referenced |= {row["item_id"] for row in table(twin["root"] / "job" / "references-held_out.csv")}
    assert immature and not immature & referenced
    partitions = {row["as_of"]: row["partition"] for row in items}
    assert partitions == {"2011-01-01": "dev", "2011-02-01": "dev", "2011-03-01": "", "2011-04-01": "held_out", "2011-05-01": "", "2011-06-01": ""}


def test_the_dev_references_hold_one_row_per_mature_dev_item(twin):
    assert build(twin)[0] == 0
    dev = {row["item_id"] for row in table(twin["build"] / "items.csv") if row["partition"] == "dev" and row["mature"] == "true"}
    rows = [row["item_id"] for row in table(twin["build"] / "references-dev.csv")]
    assert sorted(rows) == sorted(dev) and len(rows) == 10


def test_build_json_digests_equal_the_files_it_names(twin):
    assert build(twin)[0] == 0
    build_json = json.loads((twin["build"] / "build.json").read_text(encoding="utf-8"))
    schema_path = Path(__file__).resolve().parents[1] / "contracts/ml-scores-1/ranking-build.schema.json"
    jsonschema.Draft202012Validator(json.loads(schema_path.read_text(encoding="utf-8"))).validate(build_json)
    # `files` are the ranking files Hypotrail reads; `kit_files` the ones only the kit reads.
    assert set(build_json["files"]) == {"items.csv", "references-dev.csv"} and set(build_json["kit_files"]) == {"features.csv"}
    files = {**build_json["files"], **build_json["kit_files"]}
    assert files == {
        name: {"sha256": sha256(twin["build"] / name), "size_bytes": (twin["build"] / name).stat().st_size}
        for name in files
    }


def test_two_builds_are_byte_identical(twin):
    first, second = twin["root"] / "one", twin["root"] / "two"
    for out in (first, second):
        assert build({**twin, "build": out})[0] == 0
    names = sorted(path.name for path in first.iterdir())
    assert names == sorted(path.name for path in second.iterdir()) and "build.json" in names
    assert all((first / name).read_bytes() == (second / name).read_bytes() for name in names)


def test_the_build_reports_the_positive_rate_of_each_dev_date_and_of_no_other_date(twin):
    code, printed = build(twin)
    assert code == 0
    rates = json.loads((twin["build"] / "build.json").read_text(encoding="utf-8"))["positive_rate"]
    assert rates == {"2011-01-01": 0.5, "2011-02-01": 0.0}
    assert printed["details"]["positive_rate"] == rates


def test_the_held_out_references_are_refused_outside_the_evaluator_entry_point(twin):
    code, printed = build(twin, "--held-out")
    assert (code, printed["code"]) == (9, "HELD_OUT_REFUSED")
    assert not list(twin["root"].rglob("references-held_out.csv"))
    assert build(twin)[0] == 0
    assert not list(twin["root"].rglob("references-held_out.csv"))


def test_local_evaluator_build_refuses_before_opening_the_lock_or_frame(twin):
    missing = twin["root"] / "missing"
    done = evaluator_cli("build", "--lock", missing, "--frame", missing, "--out", missing, job=False)
    assert done.returncode == 9
    assert done.stderr.startswith("HELD_OUT_REFUSED:")
    assert not missing.exists()


def test_evaluator_build_refuses_a_second_run_before_reading_the_workbook(twin):
    assert evaluator_build(twin, twin["root"] / "first").returncode == 0
    twin["lock"].unlink()
    second = twin["root"] / "second"
    done = evaluator_build(twin, second)
    assert done.returncode == 8
    assert done.stderr.startswith("EVALUATION_READING_SPENT:")
    assert not second.exists()


def test_the_evaluator_entry_point_writes_the_held_out_references(twin):
    job = twin["root"] / "job"
    assert evaluator_build(twin, job).returncode == 0
    labels = {row["item_id"]: row["label"] for row in table(job / "references-held_out.csv")}
    assert labels["10007@2011-04-01"] == "1" and len(labels) == 7
    reference_file = job / "references-held_out.csv"
    assert json.loads((job / "build.json").read_text(encoding="utf-8"))["files"][reference_file.name] == {
        "sha256": sha256(reference_file), "size_bytes": reference_file.stat().st_size,
    }


def test_a_label_cutoff_that_is_not_the_day_after_the_last_observed_day_is_refused(twin):
    twin["frame"].write_text(twin["frame"].read_text(encoding="utf-8").replace("2011-05-16", "2011-05-20"), encoding="utf-8")
    code, printed = build(twin)
    assert (code, printed["code"]) == (6, "LABEL_CUTOFF_MISMATCH")
    assert not (twin["build"] / "items.csv").exists()
