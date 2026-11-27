"""The C2 check of the end-to-end tests: a Study's References hold exactly one row per mature dev Item and none other. Offline; no Hypotrail is run."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "e2e"))

from e2e_support import references_problems  # noqa: E402

ITEMS = [
    {"item_id": "1@2011-01-01", "partition": "dev", "mature": "true"},
    {"item_id": "2@2011-01-01", "partition": "dev", "mature": "true"},
    {"item_id": "1@2011-06-01", "partition": "held_out", "mature": "true"},
    {"item_id": "1@2011-10-01", "partition": "", "mature": "false"},
]


def test_one_row_per_mature_dev_item_passes():
    assert references_problems(["2@2011-01-01", "1@2011-01-01"], ITEMS) == []


def test_a_duplicate_row_is_a_problem_even_when_the_sets_are_equal():
    assert references_problems(["1@2011-01-01", "2@2011-01-01", "1@2011-01-01"], ITEMS) != []


def test_a_missing_or_an_extra_or_an_immature_item_is_a_problem():
    assert references_problems(["1@2011-01-01"], ITEMS) != []
    assert references_problems(["1@2011-01-01", "2@2011-01-01", "1@2011-06-01"], ITEMS) != []
    assert references_problems(["1@2011-01-01", "2@2011-01-01", "1@2011-10-01"], ITEMS) != []


def test_a_references_mismatch_reports_the_count_without_subject_ids():
    unexpected = "1@2011-06-01"
    problems = references_problems(["1@2011-01-01", "2@2011-01-01", unexpected], ITEMS)
    assert len(problems) == 1
    assert unexpected not in problems[0]
