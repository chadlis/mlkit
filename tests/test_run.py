"""The reference run (recency) on the synthetic twin: what it writes, what it counts, and its metric. Offline; no model call."""

import csv
import gzip
import io
import json

import pytest

from mlkit.run import recall_at_top
from twin import build, run_reference, sha256


def registry(twin):
    path = twin["root"] / "experiments" / "registry.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_the_reference_run_scores_the_mature_dev_items_by_recency_and_writes_its_preds(twin):
    assert build(twin)[0] == 0
    code, printed = run_reference(twin)
    assert code == 0
    run_id = printed["details"]["run_id"]
    with gzip.open(twin["root"] / "preds" / f"{run_id}.csv.gz", "rt", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    assert reader.fieldnames == ["entity_id", "as_of", "window", "mature", "label", "score"]
    assert {(row["window"], row["mature"]) for row in rows} == {("dev", "true")} and len(rows) == 10
    first = {row["entity_id"]: row for row in rows if row["as_of"] == "2011-01-01"}
    assert first["10001"]["score"] == "-17" and first["10001"]["label"] == "1"


def test_the_reference_run_is_counted_in_the_registry_with_its_frame_its_dataset_and_its_metric(twin):
    assert build(twin)[0] == 0
    code, printed = run_reference(twin)
    assert code == 0
    [line] = registry(twin)
    assert line["run_id"] == printed["details"]["run_id"] == "r-0001"
    assert (line["kind"], line["status"], line["candidates_compared"]) == ("reference", "counted", 0)
    assert line["dataset_sha256"] == sha256(twin["build"] / "items.csv")
    assert line["preds_sha256"] == sha256(twin["root"] / "preds" / "r-0001.csv.gz")
    build_json = json.loads((twin["build"] / "build.json").read_text(encoding="utf-8"))
    assert line["frame_digest"] == build_json["frame_digest"]
    # 2011-01-01: 10001 (-17) and 10002, 10003 (-12) and 10004 (-31); top half by score then item_id: 10002, 10003; positives 10001, 10003.
    # 2011-02-01: no positive, so the date has no recall and is left out of the mean.
    assert line["metric"] == {"name": "recall_at_top_fraction", "fraction": 0.5, "value": 0.5, "per_date": {"2011-01-01": 0.5, "2011-02-01": None}}
    assert run_reference(twin)[1]["details"]["run_id"] == "r-0002"


def test_a_run_on_files_the_build_did_not_produce_is_refused_and_recorded_as_refused(twin):
    assert build(twin)[0] == 0
    with (twin["build"] / "features.csv").open("a", encoding="utf-8") as handle:
        handle.write("10001@2011-03-01,1,1,1.00\n")
    code, printed = run_reference(twin)
    assert (code, printed["code"]) == (6, "BUILD_DIGEST_MISMATCH")
    [line] = registry(twin)
    assert line["status"] == "refused" and line["code"] == "BUILD_DIGEST_MISMATCH"
    assert not (twin["root"] / "preds" / f"{line['run_id']}.csv.gz").exists()


def test_a_run_under_another_frame_than_the_build_is_refused(twin):
    assert build(twin)[0] == 0
    twin["frame"].write_text(twin["frame"].read_text(encoding="utf-8").replace("fraction: 0.5", "fraction: 0.2"), encoding="utf-8")
    assert run_reference(twin)[1]["code"] == "FRAME_CHANGED"


@pytest.mark.parametrize("missing", ["sha256", "size_bytes"])
def test_incomplete_versioned_build_metadata_is_counted_as_a_refusal(twin, missing):
    assert build(twin)[0] == 0
    path = twin["build"] / "build.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    del metadata["files"]["items.csv"][missing]
    path.write_text(json.dumps(metadata), encoding="utf-8")
    code, printed = run_reference(twin)
    assert (code, printed["code"]) == (6, "BUILD_DIGEST_MISMATCH")
    assert registry(twin)[0]["status"] == "refused"


def test_an_existing_digest_only_build_can_still_be_launched(twin):
    assert build(twin)[0] == 0
    path = twin["build"] / "build.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    del metadata["schema_version"]
    for key in ("files", "kit_files"):
        metadata[key] = {name: entry["sha256"] for name, entry in metadata[key].items()}
    path.write_text(json.dumps(metadata), encoding="utf-8")
    assert run_reference(twin)[0] == 0
    assert registry(twin)[0]["dataset_sha256"] == sha256(twin["build"] / "items.csv")


@pytest.mark.parametrize(("rows", "expected"), [
    # (as_of, item_id, score, label)
    ([("d", "a@d", 3.0, 1), ("d", "b@d", 2.0, 0), ("d", "c@d", 1.0, 1), ("d", "e@d", 0.0, 0)], 0.5),
    # A tie at the cut goes to the smaller item_id.
    ([("d", "c@d", 1.0, 1), ("d", "b@d", 1.0, 0), ("d", "a@d", 1.0, 0), ("d", "e@d", 0.0, 0)], 0.0),
    # Five Items: the top half is ceil(2.5) = 3.
    ([("d", f"{x}@d", float(s), y) for x, s, y in [("a", 5, 0), ("b", 4, 0), ("c", 3, 1), ("e", 2, 0), ("f", 1, 1)]], 0.5),
    # Two dates, averaged.
    ([("d", "a@d", 1.0, 1), ("d", "b@d", 0.0, 0), ("e", "a@e", 0.0, 1), ("e", "b@e", 1.0, 0)], 0.5),
])
def test_recall_among_the_top_fraction_per_date_is_averaged_over_the_dates_that_have_a_positive(rows, expected):
    value, _ = recall_at_top(rows, 0.5)
    assert value == expected
