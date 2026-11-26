"""The builder's and the exporter's files on the synthetic twin validate against the copied contracts `ml-scores/1`, `ranking-items/1` and `ranking-reference/1`. Offline; no model call."""

import csv
import io
import json
from pathlib import Path

import jsonschema

from mlkit import evaluator
from twin import build, export, run_reference

CONTRACT = Path(__file__).resolve().parents[1] / "contracts" / "ml-scores-1"


def problems(path, schema):
    if path.suffix == ".json":
        document = json.loads(path.read_text(encoding="utf-8"))
    else:
        reader = csv.DictReader(io.StringIO(path.read_text(encoding="utf-8"), newline=""))
        rows = list(reader)
        document = {"columns": list(reader.fieldnames or []), "rows": rows}
    checker = jsonschema.Draft202012Validator(json.loads((CONTRACT / schema).read_text(encoding="utf-8")))
    return [error.message for error in checker.iter_errors(document)]


def test_items_and_both_references_files_validate_against_ranking_items_and_ranking_reference(twin):
    assert build(twin)[0] == 0
    job = twin["root"] / "job"
    assert evaluator.main(["build", "--lock", str(twin["lock"]), "--data-dir", str(twin["data"]),
                           "--frame", str(twin["frame"]), "--out", str(job)]) == 0
    assert problems(twin["build"] / "items.csv", "ranking-items.schema.json") == []
    assert problems(twin["build"] / "references-dev.csv", "ranking-reference.schema.json") == []
    assert problems(job / "references-held_out.csv", "ranking-reference.schema.json") == []


def test_the_export_of_a_run_validates_against_the_three_ml_scores_schemas(twin):
    assert build(twin)[0] == 0
    code, printed = run_reference(twin)
    assert code == 0
    assert export(twin, printed["details"]["run_id"])[0] == 0
    assert problems(twin["export"] / "scores.csv", "scores.schema.json") == []
    assert problems(twin["export"] / "mapping.json", "mapping.schema.json") == []
    assert problems(twin["export"] / "population.json", "population.schema.json") == []
