"""The minimum launcher the reference run needs: `mlkit run --reference` scores the recency rule on the mature dev Items, writes `preds/<run_id>.csv.gz` and appends its line, refused runs included, to `experiments/registry.jsonl`."""

import csv
import datetime as dt
import gzip
import hashlib
import io
import json
import math
import subprocess
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

from mlkit import frame as frames
from mlkit.errors import EXIT_DATA, EXIT_INVALID, KitError

PREDS_COLUMNS = ["entity_id", "as_of", "window", "mature", "label", "score"]
REGISTRY = Path("experiments") / "registry.jsonl"


def recall_at_top(rows, fraction: float) -> tuple[float | None, dict[str, float | None]]:
    """Recall among the top `fraction` of scores per date (ceil of the count; ties by item_id ascending), averaged over the dates that hold a positive.

    `rows` holds (as_of, item_id, score, label)."""
    by_date = defaultdict(list)
    for as_of, item_id, score, label in rows:
        by_date[as_of].append((-float(score), item_id, int(label)))
    per_date = {}
    for as_of, ranked in sorted(by_date.items()):
        ranked.sort()
        positives = sum(label for _, _, label in ranked)
        top = math.ceil(Fraction(str(fraction)) * len(ranked))
        per_date[as_of] = sum(label for _, _, label in ranked[:top]) / positives if positives else None
    values = [value for value in per_date.values() if value is not None]
    return (sum(values) / len(values) if values else None), per_date


def _table(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def registry_lines(workdir: Path) -> list[dict]:
    path = workdir / REGISTRY
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _append(workdir: Path, line: dict) -> None:
    path = workdir / REGISTRY
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(line, sort_keys=True) + "\n")


def kit_commit() -> str:
    done = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent, capture_output=True, text=True)
    return done.stdout.strip() if done.returncode == 0 else "unknown"


def _checked_build(build_dir: Path, frame: frames.Frame) -> dict:
    try:
        report = json.loads((build_dir / "build.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise KitError("BUILD_MISSING", EXIT_DATA, f"no build.json in {build_dir}: run mlkit build first", {"build": str(build_dir)}) from None
    for name, digest in {**report["files"], **report["kit_files"]}.items():
        path = build_dir / name
        if not path.exists() or _sha256(path) != digest:
            raise KitError("BUILD_DIGEST_MISMATCH", EXIT_DATA, f"{name} is not the file the build wrote", {"file": str(path)})
    if report["frame_digest"] != frame.digest:
        raise KitError("FRAME_CHANGED", EXIT_INVALID, "the frame is not the one the build was made with: build again",
                       {"build_frame_digest": report["frame_digest"], "frame_digest": frame.digest})
    return report


def _preds_bytes(rows: list[list]) -> bytes:
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(PREDS_COLUMNS)
    writer.writerows(rows)
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0, filename="") as handle:
        handle.write(text.getvalue().encode("utf-8"))
    return buffer.getvalue()


def run_reference(frame_path: Path, build_dir: Path, workdir: Path) -> dict:
    """Scores the reference rule, `score = -recency_days`: the more recent the last purchase, the higher the rank."""
    frame = frames.load(frame_path)
    run_id = f"r-{len(registry_lines(workdir)) + 1:04d}"
    time = dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    base = {"run_id": run_id, "time": time, "kind": "reference", "frame_digest": frame.digest}
    try:
        report = _checked_build(build_dir, frame)
    except KitError as error:
        _append(workdir, {**base, "status": "refused", "code": error.code, "message": error.message})
        raise
    recency = {row["item_id"]: int(row["recency_days"]) for row in _table(build_dir / "features.csv")}
    labels = {row["item_id"]: row["label"] for row in _table(build_dir / "references-dev.csv")}
    rows = []
    for item in _table(build_dir / "items.csv"):
        if item["partition"] == "dev" and item["mature"] == "true":
            rows.append([item["entity_id"], item["as_of"], "dev", "true", labels[item["item_id"]], -recency[item["item_id"]]])
    value, per_date = recall_at_top([(r[1], f"{r[0]}@{r[1]}", r[5], r[4]) for r in rows], frame.fraction)
    preds = workdir / "preds" / f"{run_id}.csv.gz"
    preds.parent.mkdir(parents=True, exist_ok=True)
    preds.write_bytes(_preds_bytes(rows))
    line = {**base, "status": "counted", "kit_commit": kit_commit(), "dataset_sha256": report["files"]["items.csv"],
            "candidates_compared": 0, "preds": preds.relative_to(workdir).as_posix(), "preds_sha256": _sha256(preds),
            "metric": {"name": frame.values["metric"]["name"], "fraction": frame.fraction, "value": value, "per_date": per_date}}
    _append(workdir, line)
    return line
