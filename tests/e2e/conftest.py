"""The end-to-end tests run in `e2e.yml` only (`MLKIT_E2E=1`): on the twin downloaded by `mlkit fetch`, against the Hypotrail checkout of `hypotrail.pin` in `./hypotrail` (or `HYPOTRAIL_CHECKOUT`), installed with `uv pip install`."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from e2e_support import ROOT, kit

HERE = Path(__file__).resolve().parent


def pytest_collection_modifyitems(config, items):
    if os.environ.get("MLKIT_E2E") == "1":
        return
    skip = pytest.mark.skip(reason="run by e2e.yml with MLKIT_E2E=1, on the downloaded twin and the pinned Hypotrail")
    for item in items:
        if HERE in Path(item.path).resolve().parents:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def produced(tmp_path_factory):
    """`mlkit build`, `mlkit run --reference`, `mlkit run --pipeline examples/second.py` and an `mlkit export` of each on the twin, in a
    scratch clone of the kit, whose commits a citation of its decision log can name. A kit failure here is an error, never the expected failure."""
    work = tmp_path_factory.mktemp("kit") / "mlkit"
    subprocess.run(["git", "clone", "--quiet", str(ROOT), str(work)], check=True)
    data = ROOT / "data"
    kit("build", "--data-dir", data, "--out", work / "build", cwd=work)
    reference = kit("run", "--reference", "--build", work / "build", cwd=work)
    kit("export", "--run", reference["run_id"], "--out", work / "export", "--without-settings", cwd=work)
    second = kit("run", "--pipeline", ROOT / "examples" / "second.py", "--build", work / "build", cwd=work)
    kit("export", "--run", second["run_id"], "--out", work / "export-second", "--without-settings", cwd=work)
    registry = {line["run_id"]: line for line in map(json.loads, (work / "experiments" / "registry.jsonl").read_text(encoding="utf-8").splitlines())}
    return {"work": work, "build": work / "build", "export": work / "export", "run": registry[reference["run_id"]],
            "export_second": work / "export-second", "run_second": registry[second["run_id"]]}
