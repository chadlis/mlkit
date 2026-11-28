"""The declared process context of the owner's protected evaluator job."""

import os
from pathlib import Path

from mlkit import decisions
from mlkit.errors import EXIT_HELD_OUT, EXIT_INVALID, KitError

JOB = {
    "GITHUB_ACTIONS": "true",
    "GITHUB_EVENT_NAME": "workflow_dispatch",
    "GITHUB_REF": "refs/heads/main",
    "GITHUB_REPOSITORY": decisions.KIT,
    "GITHUB_WORKFLOW_REF": f"{decisions.KIT}/.github/workflows/evaluator.yml@refs/heads/main",
    "GITHUB_JOB": "held-out-reading",
    "GITHUB_SERVER_URL": "https://github.com",
    "GITHUB_ACTOR": "chadlis",
}


def require() -> None:
    if decisions.process() != "evaluator" or any(os.environ.get(key) != value for key, value in JOB.items()):
        raise KitError("HELD_OUT_REFUSED", EXIT_HELD_OUT, "the held-out Partition requires the protected evaluator job")


def require_outside_checkout(*paths: Path) -> None:
    for path in paths:
        located = path.resolve()
        markers = (parent / ".git" for parent in (located, *located.parents))
        if any(marker.is_file() or (marker / "HEAD").is_file() for marker in markers):
            raise KitError("EVALUATION_PATH_NOT_PRIVATE", EXIT_INVALID, "evaluator data and output paths must be outside Git worktrees")
