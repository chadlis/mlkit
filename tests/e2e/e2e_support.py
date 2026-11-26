"""Helpers of the end-to-end tests: the kit and Hypotrail as subprocesses, and the Hypotrail checkout of `hypotrail.pin`."""

import csv
from collections import Counter
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = Path(os.environ.get("HYPOTRAIL_CHECKOUT", ROOT / "hypotrail")).resolve() / "examples"
WORKLOAD = "online_retail_ii"


class HypotrailNotReady(Exception):
    """Hypotrail refuses `online_retail_ii` as an unknown Workload: the one expected failure until its ranking Track imports, assesses and compares."""


def kit(*args, cwd: Path) -> dict:
    done = subprocess.run([sys.executable, "-m", "mlkit.cli", *map(str, args), "--json"], cwd=cwd, capture_output=True, text=True)
    printed = json.loads(done.stdout)
    assert done.returncode == 0, printed
    return printed["details"]


def hypotrail_raw(*args) -> tuple[int, dict]:
    done = subprocess.run([sys.executable, "-m", "hypotrail", *map(str, args), "--json"], capture_output=True, text=True)
    try:
        printed = json.loads(done.stdout)
    except json.JSONDecodeError:
        printed = {"ok": False, "stdout": done.stdout, "stderr": done.stderr}
    return done.returncode, printed


def hypotrail(*args) -> dict:
    code, printed = hypotrail_raw(*args)
    if code != 0:
        error = printed.get("error") or {}
        said = f"hypotrail {' '.join(map(str, args))} exited {code}: {printed}"
        if error.get("code") == "UNKNOWN_WORKLOAD" and (error.get("details") or {}).get("workload") == WORKLOAD:
            raise HypotrailNotReady(said)
        raise AssertionError(said)
    return printed


def found(document, key):
    """Every value under `key` anywhere in a printed object: the key names are the ranking Track's (M1) to fix."""
    if isinstance(document, dict):
        for name, value in document.items():
            if name == key:
                yield value
            yield from found(value, key)
    elif isinstance(document, list):
        for value in document:
            yield from found(value, key)


def table(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def references_problems(held: list[str], items: list[dict]) -> list[str]:
    """What keeps `held`, the Item IDs of a References set's rows, from being one row per mature dev Item: counts, not only sets."""
    expected = Counter(row["item_id"] for row in items if row["partition"] == "dev" and row["mature"] == "true")
    rows = Counter(held)
    problems = [f"{item_id} has {count} rows" for item_id, count in sorted(rows.items()) if count > 1]
    problems += [f"{item_id} has no row" for item_id in sorted(expected - rows)]
    problems += [f"{item_id} is not a mature dev Item" for item_id in sorted(set(rows) - set(expected))]
    return problems
