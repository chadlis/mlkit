"""The dev end-to-end test (D-170): the kit's exports of the reference run and of `examples/second.py`, each imported and assessed by Hypotrail on the twin, then compared,
and the kit's `PROXY` decision on that Comparison cited by a Hypotrail Decision.

The `online_retail_ii` Workload and its public development build are staged in private scratch directories for the ranking commands."""

import json

import pytest

from e2e_support import WORKLOAD, HypotrailNotReady, found, hypotrail, proxy_decision_is_cited_by_hypotrail, stage_dev_workload, table

SCORER = "ranking_recall_at_top_v1"

pytestmark = pytest.mark.xfail(
    strict=True,
    raises=HypotrailNotReady,
    reason="Hypotrail's ranking Track does not import and assess (M1) nor compare (M2) yet",
)


def imported_and_assessed(export, study, examples, request_id, references_id):
    population = json.loads((export / "population.json").read_text(encoding="utf-8"))["item_ids"]
    imported = hypotrail("import", "ml", "--study", study, "--source", export / "scores.csv", "--mapping", export / "mapping.json",
                         "--population", export / "population.json", "--request-id", request_id, "--examples-dir", examples)
    assert list(found(imported, "produced")) == [len(population)]
    mapping = json.loads((export / "mapping.json").read_text(encoding="utf-8"))
    assert mapping["dataset_sha256"] in set(found(imported, "dataset_sha256"))
    assert (export / "scores.csv").read_text(encoding="utf-8").splitlines()[0] == "item_id,score"
    assert all("label" not in path.read_text(encoding="utf-8") for path in export.iterdir())
    assert {row["item_id"] for row in table(export / "scores.csv")} == set(population)
    assessed = hypotrail("assess", "--study", study, "--observations", imported["observation_set_id"], "--scorer", SCORER,
                         "--references", references_id, "--examples-dir", examples)
    return assessed["assessment"]


def test_two_runs_exports_are_assessed_by_hypotrail_with_the_kit_s_metric_compared_once_and_decided_by_a_cited_kit_proxy(produced, tmp_path):
    build_json = json.loads((produced["build"] / "build.json").read_text(encoding="utf-8"))
    examples, build = stage_dev_workload(produced["build"], tmp_path / "ranking")
    verified = hypotrail("data", "verify", "--workload", WORKLOAD, "--examples-dir", examples, "--build-dir", build)
    assert all(source["status"] == "verified" for source in verified["datasets"])
    metadata = {(source["sha256"], source["size_bytes"]) for source in verified["datasets"]}
    assert {(entry["sha256"], entry["size_bytes"]) for entry in build_json["files"].values()} <= metadata

    study = tmp_path / "study"
    init = hypotrail("init", "--workload", WORKLOAD, "--study", study, "--examples-dir", examples, "--build-dir", build)
    assessments = []
    for export, run, request_id in [(produced["export"], produced["run"], "k2-reference"),
                                    (produced["export_second"], produced["run_second"], "k2-second")]:
        assessment = imported_and_assessed(export, study, examples, request_id, init["references_id"])
        [value] = list(found(assessment, "value"))[:1]
        assert abs(value - run["metric"]["value"]) <= 1e-9, request_id
        assessments.append(assessment["assessment_id"])

    compared = hypotrail("compare", "--study", study, "--control", assessments[0], "--candidate", assessments[1], "--examples-dir", examples)
    [roles] = list(found(compared["comparison"], "roles"))
    assert roles == {"control_assessment_id": assessments[0], "candidate_assessment_id": assessments[1]}

    proxy_decision_is_cited_by_hypotrail(produced["work"], study, compared["comparison"]["comparison_id"], produced["run"], produced["run_second"],
                                         "k3-keep")
