"""Give the frozen Candidate a private, networkless worker with a numeric output channel."""

import argparse
import base64
import datetime as dt
import json
import math
import os
import re
import selectors
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from mlkit.errors import EXIT_DATA, KitError

IMAGE_VARIABLE = "MLKIT_EVALUATOR_WORKER_IMAGE"
IMAGE_ID = re.compile(r"sha256:[0-9a-f]{64}")
WORKER_TIMEOUT = 1800


def _unavailable() -> KitError:
    return KitError("EVALUATOR_WORKER_UNAVAILABLE", EXIT_DATA, "the isolated Candidate worker is unavailable")


def _failed() -> KitError:
    return KitError("EVALUATOR_WORKER_FAILED", EXIT_DATA, "the isolated Candidate could not produce valid scores")


def _docker() -> str:
    executable = shutil.which("docker")
    if not executable:
        raise _unavailable()
    return executable


def _docker_environment(directory: Path) -> dict[str, str]:
    return {"PATH": os.defpath, "HOME": str(directory)}


def build_image(root: Path) -> str:
    """Build from locked dependency hashes, a pinned base image and tracked kit source only."""
    docker = _docker()
    with tempfile.TemporaryDirectory(prefix="mlkit-worker-build-") as directory:
        scratch = Path(directory)
        context = scratch / "context"
        package = context / "mlkit"
        package.mkdir(parents=True)
        image = scratch / "image"
        definition = root / ".github" / "evaluator-worker.Dockerfile"
        if definition.is_symlink():
            raise _unavailable()
        shutil.copyfile(definition, context / "Dockerfile")
        for path in sorted((root / "src" / "mlkit").glob("*.py")):
            if path.is_symlink():
                raise _unavailable()
            shutil.copyfile(path, package / path.name)
        uv = shutil.which("uv")
        if not uv:
            raise _unavailable()
        requirements = scratch / "requirements.txt"
        with requirements.open("wb") as output:
            subprocess.run(
                [uv, "export", "--locked", "--no-dev", "--no-emit-project", "--format", "requirements-txt"],
                cwd=root, stdout=output, check=True, timeout=60,
            )
        subprocess.run(
            [uv, "pip", "install", "--require-hashes", "--only-binary", ":all:", "--no-deps", "--link-mode", "copy",
             "--python-version", "3.13.12", "--python-platform", "x86_64-manylinux_2_36",
             "--target", str(context / "dependencies"), "--requirement", str(requirements)],
            cwd=root, stdin=subprocess.DEVNULL, stdout=sys.stderr, check=True, timeout=300,
        )
        # Installation is checked against the lock before Docker builds with networking disabled.
        subprocess.run(
            [docker, "build", "--network=none", "--platform=linux/amd64", "--iidfile", str(image), str(context)],
            env=_docker_environment(scratch), stdin=subprocess.DEVNULL, stdout=sys.stderr, check=True, timeout=600,
        )
        identity = image.read_text(encoding="ascii").strip()
        if not IMAGE_ID.fullmatch(identity):
            raise _unavailable()
        return identity


def _bounded_output(process: subprocess.Popen, limit: int) -> bytes:
    output = bytearray()
    until = time.monotonic() + WORKER_TIMEOUT
    with selectors.DefaultSelector() as selector:
        selector.register(process.stdout, selectors.EVENT_READ)
        while True:
            remaining = until - time.monotonic()
            if remaining <= 0 or not selector.select(remaining):
                raise _failed()
            chunk = os.read(process.stdout.fileno(), min(65536, limit - len(output) + 1))
            if not chunk:
                break
            output.extend(chunk)
            if len(output) > limit:
                raise _failed()
    if process.wait(timeout=max(0, until - time.monotonic())):
        raise _failed()
    return bytes(output)


def _run_worker(image: str, payload: dict) -> bytes:
    executable = _docker()
    name = "mlkit-candidate-" + os.urandom(16).hex()
    command = [
        executable, "run", "--rm", "--pull=never", "--name", name, "--interactive",
        "--network=none", "--read-only", "--ipc=none", "--cap-drop=ALL",
        "--security-opt=no-new-privileges", "--user=65534:65534", "--pids-limit=64",
        "--memory=2g", "--log-driver=none", "--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=16m",
        image,
    ]
    with tempfile.TemporaryDirectory(prefix="mlkit-worker-client-") as client:
        environment = _docker_environment(Path(client))
        try:
            with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as request:
                # No pickle, bind mount, job environment or host FD is passed to the container.
                json.dump(payload, request, allow_nan=False, separators=(",", ":"))
                request.seek(0)
                with subprocess.Popen(
                    command, env=environment, stdin=request, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                ) as process:
                    try:
                        return _bounded_output(process, 64 * len(payload["rows"]) + 16)
                    finally:
                        if process.poll() is None:
                            process.kill()
        except (KitError, OSError, subprocess.SubprocessError, ValueError):
            # A capped or interrupted Docker client may leave the container running.
            try:
                subprocess.run(
                    [executable, "rm", "--force", name], env=environment, stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10,
                )
            except (OSError, subprocess.SubprocessError):
                pass
            raise _failed() from None


def _scores(result: bytes, count: int) -> list:
    try:
        scores = json.loads(result)
        if (
            type(scores) is not list or len(scores) != count
            or not all(type(score) in (int, float) and math.isfinite(score) for score in scores)
        ):
            raise ValueError
        return scores
    except (OverflowError, RecursionError, ValueError):
        raise _failed() from None


def score(candidate: Path, declaration: list[dict], names: tuple[str, ...], rows: list[dict],
          examples: list[tuple[dt.date, dict, int]], horizon: dt.timedelta) -> list:
    image = os.environ.get(IMAGE_VARIABLE, "")
    if not IMAGE_ID.fullmatch(image):
        raise _unavailable()
    if len(declaration) != 1:
        raise _failed()
    fields = ("item_id", "entity_id", "as_of", *names)

    def selected(row):
        return {key: row[key] for key in fields}

    try:
        request = {
            "source": base64.b64encode(candidate.read_bytes()).decode("ascii"),
            "candidate": candidate.name,
            "names": names,
            "rows": [selected(row) for row in rows],
            "examples": [[day.isoformat(), selected(row), label] for day, row, label in examples],
            "horizon_days": horizon.days,
        }
        return _scores(_run_worker(image, request), len(rows))
    except (KeyError, OSError):
        raise _failed() from None


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the isolated Candidate worker image")
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    try:
        print(build_image(args.root.resolve()))
    except (KitError, OSError, subprocess.SubprocessError, ValueError):
        error = _unavailable()
        print(f"{error.code}: {error.message}", file=sys.stderr)
        return error.exit
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
