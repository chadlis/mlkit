"""The References of a Study of the twin hold the mature dev Items only, and an immature Item is refused at import (D-170, K1)."""

import csv
import io
import json

import pytest

from e2e_support import EXAMPLES, WORKLOAD, HypotrailNotReady, hypotrail, hypotrail_raw, table

pytestmark = pytest.mark.xfail(
    strict=True,
    raises=HypotrailNotReady,
    reason="Hypotrail's ranking Track does not import and assess (M1) nor compare (M2) yet",
)


def references_of(study, spec) -> set[str]:
    [entry] = [artifact for artifact in spec["artifacts"] if artifact["ref"]["role"] == "references"]
    text = (study / entry["ref"]["path"]).read_text(encoding="utf-8")
    if entry["ref"]["path"].endswith(".csv"):
        return {row["item_id"] for row in csv.DictReader(io.StringIO(text))}
    return {json.loads(line)["item_id"] for line in text.splitlines() if line.strip()}


def test_the_study_s_references_hold_one_row_per_mature_dev_item_and_no_immature_item(produced, tmp_path):
    study = tmp_path / "study"
    init = hypotrail("init", "--workload", WORKLOAD, "--study", study, "--examples-dir", EXAMPLES)
    items = table(produced["build"] / "items.csv")
    mature_dev = {row["item_id"] for row in items if row["partition"] == "dev" and row["mature"] == "true"}
    immature = {row["item_id"] for row in items if row["mature"] == "false"}
    held = references_of(study, init["study"])
    assert held == mature_dev and not held & immature


def test_importing_a_population_that_holds_an_immature_item_is_refused(produced, tmp_path):
    study = tmp_path / "study"
    hypotrail("init", "--workload", WORKLOAD, "--study", study, "--examples-dir", EXAMPLES)
    export = produced["export"]
    immature = next(row["item_id"] for row in table(produced["build"] / "items.csv") if row["mature"] == "false")
    population = json.loads((export / "population.json").read_text(encoding="utf-8"))
    (tmp_path / "population.json").write_text(json.dumps({"item_ids": population["item_ids"] + [immature]}), encoding="utf-8")
    scores = (export / "scores.csv").read_text(encoding="utf-8") + f"{immature},0\n"
    (tmp_path / "scores.csv").write_text(scores, encoding="utf-8")
    hypotrail("import", "ml", "--study", study, "--source", export / "scores.csv", "--mapping", export / "mapping.json",
              "--population", export / "population.json", "--request-id", "k1-accepted", "--examples-dir", EXAMPLES)
    code, printed = hypotrail_raw("import", "ml", "--study", study, "--source", tmp_path / "scores.csv", "--mapping", export / "mapping.json",
                                  "--population", tmp_path / "population.json", "--request-id", "k1-immature", "--examples-dir", EXAMPLES)
    assert code == 2 and printed["ok"] is False
