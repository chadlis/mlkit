"""The real dev build of the twin: its chance band and its ceiling, and the reference under a permuted target scoring inside the band. Kit only; no Hypotrail."""

from e2e_support import kit, table
from mlkit.run import ceiling, chance_band


def test_the_chance_band_of_the_dev_build_is_the_one_the_proxy_computed(built):
    labels = {row["item_id"]: int(row["label"]) for row in table(built / "references-dev.csv")}
    rows = [(item["as_of"], labels[item["item_id"]]) for item in table(built / "items.csv")
            if item["partition"] == "dev" and item["mature"] == "true"]
    _, low, high = chance_band(rows, 0.1)
    assert (round(low, 4), round(high, 4)) == (0.0947, 0.1056)


def test_the_ceiling_of_the_dev_build_is_the_one_the_proxy_measured(built):
    labels = {row["item_id"]: int(row["label"]) for row in table(built / "references-dev.csv")}
    rows = [(item["as_of"], labels[item["item_id"]]) for item in table(built / "items.csv") if item["partition"] == "dev" and item["mature"] == "true"]
    assert round(ceiling(rows, 0.1), 3) == 0.238


def test_the_reference_under_a_permuted_target_scores_at_chance_on_the_dev_build(produced):
    done = kit("run", "--reference", "--null", "--build", produced["build"], cwd=produced["work"])
    assert done["null"]["passed"] is True
