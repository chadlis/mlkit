"""The end-to-end tests run in `e2e.yml` only (`MLKIT_E2E=1`): on the twin downloaded by `mlkit fetch`, against the Hypotrail checkout of `hypotrail.pin` in `./hypotrail` (or `HYPOTRAIL_CHECKOUT`), installed with `uv pip install`."""

import json
import os
import shutil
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
    """`mlkit build`, `mlkit run --reference` and `mlkit export` on the twin, in a scratch directory. A kit failure here is an error, never the expected failure."""
    work = tmp_path_factory.mktemp("kit")
    for name in ("data.lock.json", "frame.yaml"):
        shutil.copy(ROOT / name, work / name)
    data = ROOT / "data"
    kit("build", "--data-dir", data, "--out", work / "build", cwd=work)
    run = kit("run", "--reference", "--build", work / "build", cwd=work)
    kit("export", "--run", run["run_id"], "--out", work / "export", "--without-settings", cwd=work)
    registry = [json.loads(line) for line in (work / "experiments" / "registry.jsonl").read_text(encoding="utf-8").splitlines()]
    return {"work": work, "build": work / "build", "export": work / "export", "run": registry[-1]}
