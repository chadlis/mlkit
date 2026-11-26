"""The kit's decision log cited by Hypotrail (C4 of D-172 on chadlis/hypotrail#75), on a Workload the pinned Hypotrail already holds.

The dev end-to-end test makes the same calls on the twin's Comparison; until Hypotrail's ranking Track compares (M2) it never
reaches them, so this test runs them now, on a Study of `bike_day` whose References id stands in for the Comparison."""

from e2e_support import EXAMPLES, hypotrail, proxy_decision_is_cited_by_hypotrail


def test_a_kit_proxy_decision_is_cited_byte_for_byte_by_a_hypotrail_proxy_decision(produced, tmp_path):
    study = tmp_path / "study"
    init = hypotrail("init", "--workload", "bike_day", "--study", study, "--examples-dir", EXAMPLES)
    decision = proxy_decision_is_cited_by_hypotrail(produced["work"], study, init["references_id"], produced["run"], produced["run_second"],
                                                    "k3-citation")
    assert decision["cited_ids"] == [init["references_id"]]
