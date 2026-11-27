"""The copied contracts under `contracts/` (D-172 on chadlis/hypotrail#75): each copy matches its line in `contracts.lock.json`, and each schema accepts its examples and refuses its refused cases. Offline; no model call."""

import csv
import hashlib
import io
import json
from pathlib import Path

import jsonschema
import pytest

ROOT = Path(__file__).resolve().parents[1]
CONTRACTS = ROOT / "contracts"
SCHEMAS = sorted(CONTRACTS.glob("*/*.schema.json"))
SCORES = CONTRACTS / "ml-scores-1"
SCHEMA_OF = {
    "mapping.json": "mapping.schema.json",
    "population.json": "population.schema.json",
    "scores.csv": "scores.schema.json",
    "items.csv": "ranking-items.schema.json",
    "references-dev.csv": "ranking-reference.schema.json",
    "build.json": "ranking-build.schema.json",
}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path):
    return [json.loads(text) for text in path.read_text(encoding="utf-8").splitlines() if text.strip()]


def validator(directory, name):
    return jsonschema.Draft202012Validator(load(CONTRACTS / directory / name))


def table(path):
    """A CSV file as `{"columns": header, "rows": [row objects of strings]}`, as `ml-scores-1/README.md` says."""
    reader = csv.DictReader(io.StringIO(path.read_text(encoding="utf-8"), newline=""))
    rows = list(reader)
    return {"columns": list(reader.fieldnames or []), "rows": rows}


def score_file_problems(path):
    document = load(path) if path.suffix == ".json" else table(path)
    return list(validator("ml-scores-1", SCHEMA_OF[path.name]).iter_errors(document))


def directory_digest(directory: Path) -> str:
    files = sorted(path for path in directory.rglob("*") if path.is_file())
    manifest = "".join(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(directory).as_posix()}\n" for path in files)
    return hashlib.sha256(manifest.encode("utf-8")).hexdigest()


def test_each_copy_matches_its_line_in_the_lock_and_every_contract_directory_is_locked():
    lock = load(ROOT / "contracts.lock.json")["contracts"]
    for entry in lock:
        assert set(entry) == {"name", "version", "owner", "owner_commit", "sha256"}
        assert len(entry["owner_commit"]) == 40 and entry["owner"] in {"chadlis/hypotrail", "chadlis/agentkit"}
        assert entry["version"] == int(entry["name"].rsplit("/", 1)[1])
        directory = CONTRACTS / entry["name"].replace("/", "-")
        assert directory_digest(directory) == entry["sha256"], f"{directory.name} differs from its owner's copy at {entry['owner_commit']}"
    assert {path.name for path in CONTRACTS.iterdir() if path.is_dir()} == {entry["name"].replace("/", "-") for entry in lock}


@pytest.mark.parametrize("path", SCHEMAS, ids=[f"{p.parent.name}/{p.name}" for p in SCHEMAS])
def test_each_schema_is_a_valid_draft_2020_12_schema_whose_id_names_its_directory(path):
    schema = load(path)
    jsonschema.Draft202012Validator.check_schema(schema)
    assert schema["$id"].endswith(f"/contracts/{path.parent.name}/{path.name}")


@pytest.mark.parametrize("name", sorted(SCHEMA_OF))
def test_each_score_file_example_is_accepted(name):
    assert score_file_problems(SCORES / "examples" / name) == []


def test_each_refused_score_file_case_is_refused_by_the_schemas_exactly_when_it_says_schema():
    for case in sorted(path for path in (SCORES / "examples" / "refused").iterdir() if path.is_dir()):
        expected = load(case / "expected.json")
        refused = any(score_file_problems(path) for path in case.iterdir() if path.name in SCHEMA_OF)
        assert refused == (expected["caught_by"] == "schema"), case.name


def test_the_decision_log_and_citation_examples_are_accepted_and_the_refused_ones_refused():
    examples = CONTRACTS / "kit-decision-1" / "examples"
    line, citation = validator("kit-decision-1", "line.schema.json"), validator("kit-decision-1", "citation.schema.json")
    assert all(not list(line.iter_errors(entry)) for entry in lines(examples / "log.jsonl"))
    assert all(list(line.iter_errors(case["line"])) for case in lines(examples / "refused.jsonl"))
    assert all(not list(citation.iter_errors(text)) for text in (examples / "citations.txt").read_text(encoding="utf-8").splitlines())
    assert all(list(citation.iter_errors(text)) for text in (examples / "refused-citations.txt").read_text(encoding="utf-8").splitlines())


@pytest.mark.parametrize(("directory", "schema", "accepted"), [
    ("kit-aggregate-1", "aggregate.schema.json", ["aggregate.json", "aggregate-decided.json"]),
    ("kit-status-1", "status.schema.json", ["status.json"]),
])
def test_the_report_and_status_examples_are_accepted_and_each_refused_document_is_refused(directory, schema, accepted):
    checker = validator(directory, schema)
    for name in accepted:
        assert not list(checker.iter_errors(load(CONTRACTS / directory / "examples" / name))), name
    for case in lines(CONTRACTS / directory / "examples" / "refused.jsonl"):
        assert list(checker.iter_errors(case["document"])), case["case"]
