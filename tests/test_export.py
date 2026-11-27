"""The exporter on the synthetic twin: `scores.csv`, `mapping.json` and `population.json` of a counted run, and nothing of its labels. Offline; no model call."""

import csv
import gzip
import json

from twin import build, cli, export, run_reference, sha256

SENTINEL = "73193917"


def counted_run(twin):
    assert build(twin)[0] == 0
    code, printed = run_reference(twin)
    assert code == 0
    return printed["details"]["run_id"]


def test_the_header_of_scores_csv_is_item_id_score_and_its_rows_are_the_population(twin):
    run_id = counted_run(twin)
    assert export(twin, run_id)[0] == 0
    text = (twin["export"] / "scores.csv").read_text(encoding="utf-8")
    assert text.splitlines()[0] == "item_id,score"
    rows = [line.split(",")[0] for line in text.splitlines()[1:]]
    population = json.loads((twin["export"] / "population.json").read_text(encoding="utf-8"))["item_ids"]
    assert sorted(rows) == sorted(population) and len(rows) == len(set(rows)) == 10


def test_the_mapping_declares_the_digest_of_items_csv_and_the_run(twin):
    run_id = counted_run(twin)
    assert export(twin, run_id)[0] == 0
    mapping = json.loads((twin["export"] / "mapping.json").read_text(encoding="utf-8"))
    line = json.loads((twin["root"] / "experiments" / "registry.jsonl").read_text(encoding="utf-8"))
    assert (mapping["row_id"], mapping["y_pred"]) == ("item_id", "score")
    assert mapping["dataset_sha256"] == sha256(twin["build"] / "items.csv")
    assert mapping["settings"] == {"kit_commit": line["kit_commit"], "run_id": run_id, "frame_digest": line["frame_digest"], "candidates_compared": 0}
    assert mapping["generated_at"] == line["time"]


def test_without_settings_leaves_settings_out_of_the_mapping_only(twin):
    run_id = counted_run(twin)
    assert export(twin, run_id)[0] == 0
    full = json.loads((twin["export"] / "mapping.json").read_text(encoding="utf-8"))
    assert export(twin, run_id, "--without-settings")[0] == 0
    bare = json.loads((twin["export"] / "mapping.json").read_text(encoding="utf-8"))
    assert "settings" not in bare and {**bare, "settings": full["settings"]} == full


def test_a_sentinel_label_planted_in_the_panel_is_in_no_file_of_the_export(twin):
    # The plant gives every Item the same label, so any ranking reaches the ceiling: the "too good" stop is set out of reach.
    twin["frame"].write_text(twin["frame"].read_text(encoding="utf-8").replace("recall_over_ceiling: 0.95", "recall_over_ceiling: 1.01"), encoding="utf-8")
    assert build(twin)[0] == 0
    references = twin["build"] / "references-dev.csv"
    text = references.read_text(encoding="utf-8")
    assert SENTINEL not in text
    planted = text.replace(",1\n", f",{SENTINEL}\n").replace(",0\n", f",{SENTINEL}\n")
    references.write_text(planted, encoding="utf-8")
    report = twin["build"] / "build.json"
    build_json = json.loads(report.read_text(encoding="utf-8"))
    build_json["files"]["references-dev.csv"] = {"sha256": sha256(references), "size_bytes": references.stat().st_size}
    report.write_text(json.dumps(build_json), encoding="utf-8")
    code, printed = run_reference(twin)
    assert code == 0
    with gzip.open(twin["root"] / "preds" / f"{printed['details']['run_id']}.csv.gz", "rt", encoding="utf-8", newline="") as handle:
        assert {row["label"] for row in csv.DictReader(handle)} == {SENTINEL}  # the plant reached the file the exporter reads
    assert export(twin, printed["details"]["run_id"])[0] == 0
    files = sorted(twin["export"].iterdir())
    assert [path.name for path in files] == ["mapping.json", "population.json", "scores.csv"]
    assert all(SENTINEL not in path.read_text(encoding="utf-8") for path in files)


def test_an_export_of_an_uncounted_run_exits_2(twin):
    counted_run(twin)
    code, printed = export(twin, "r-0099")
    assert (code, printed["code"]) == (2, "RUN_NOT_COUNTED")
    assert not twin["export"].exists()


def test_an_export_of_a_refused_run_exits_2(twin):
    assert build(twin)[0] == 0
    (twin["build"] / "items.csv").write_text("item_id,entity_id,as_of,partition,mature\n", encoding="utf-8")
    assert run_reference(twin)[0] == 6
    code, printed = export(twin, "r-0001")
    assert (code, printed["code"]) == (2, "RUN_REFUSED")
    assert not twin["export"].exists()


def test_an_export_of_a_run_whose_preds_changed_since_it_was_counted_exits_2(twin):
    run_id = counted_run(twin)
    with gzip.open(twin["root"] / "preds" / f"{run_id}.csv.gz", "at", encoding="utf-8") as handle:
        handle.write("10001,2011-01-01,dev,true,1,99\n")
    assert export(twin, run_id)[1]["code"] == "PREDS_CHANGED"


def test_two_exports_of_one_run_are_byte_identical(twin):
    run_id = counted_run(twin)
    first, second = twin["root"] / "one", twin["root"] / "two"
    for out in (first, second):
        assert cli("export", "--run", run_id, "--workdir", twin["root"], "--out", out)[0] == 0
    names = sorted(path.name for path in first.iterdir())
    assert names == ["mapping.json", "population.json", "scores.csv"]
    assert all((first / name).read_bytes() == (second / name).read_bytes() for name in names)
