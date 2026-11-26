"""The dev end-to-end test of K1 (D-170): the kit's export of the reference run, imported and assessed by Hypotrail on the twin.

How the build's files reach the `online_retail_ii` Workload, and the Scorer's id, are the ranking Track's (M1) to fix; the contract-pin pull request that removes the marker sets them."""

import json

import pytest

from e2e_support import EXAMPLES, WORKLOAD, HypotrailNotReady, found, hypotrail, table

SCORER = "ranking_recall_at_top_v1"

pytestmark = pytest.mark.xfail(
    strict=True,
    raises=HypotrailNotReady,
    reason="Hypotrail's ranking Track does not import and assess (M1) nor compare (M2) yet",
)


def test_the_reference_run_s_export_is_imported_and_assessed_by_hypotrail_with_the_kit_s_metric(produced, tmp_path):
    build_json = json.loads((produced["build"] / "build.json").read_text(encoding="utf-8"))
    export = produced["export"]
    mapping = json.loads((export / "mapping.json").read_text(encoding="utf-8"))
    population = json.loads((export / "population.json").read_text(encoding="utf-8"))["item_ids"]

    verified = hypotrail("data", "verify", "--workload", WORKLOAD, "--examples-dir", EXAMPLES)
    digests = set(found(verified, "sha256"))
    assert set(build_json["files"].values()) <= digests

    study = tmp_path / "study"
    init = hypotrail("init", "--workload", WORKLOAD, "--study", study, "--examples-dir", EXAMPLES)
    imported = hypotrail("import", "ml", "--study", study, "--source", export / "scores.csv", "--mapping", export / "mapping.json",
                         "--population", export / "population.json", "--request-id", "k1-reference", "--examples-dir", EXAMPLES)
    assert list(found(imported, "produced")) == [len(population)]
    assert mapping["dataset_sha256"] in set(found(imported, "dataset_sha256"))

    assert (export / "scores.csv").read_text(encoding="utf-8").splitlines()[0] == "item_id,score"
    assert all("label" not in path.read_text(encoding="utf-8") for path in export.iterdir())
    assert {row["item_id"] for row in table(export / "scores.csv")} == set(population)

    assessed = hypotrail("assess", "--study", study, "--observations", imported["observation_set_id"], "--scorer", SCORER,
                         "--references", init["references_id"], "--examples-dir", EXAMPLES)
    [value] = list(found(assessed["assessment"], "value"))[:1]
    assert abs(value - produced["run"]["metric"]["value"]) <= 1e-9
