"""The exporter: `scores.csv`, `mapping.json` and `population.json` of a counted reference or pipeline run, in the form of `ml-scores/1` (`contracts/ml-scores-1/`).

It reads the run's preds and its registry line only, and writes no label: the score file holds `item_id` and `score`, the
score as the run wrote it, never rounded or rescaled."""

import csv
import gzip
import hashlib
import io
import json
from pathlib import Path

from mlkit import evaluator_context, gate
from mlkit.errors import EXIT_HELD_OUT, EXIT_INVALID, KitError
from mlkit.run import registry_lines

def _model(line: dict) -> str:
    return "mlkit reference: recency rule" if line["kind"] == "reference" else f"mlkit pipeline: {line['pipeline']}"


def _refused(code: str, message: str, run_id: str) -> KitError:
    return KitError(code, EXIT_INVALID, message, {"run_id": run_id})


def export(run_id: str, workdir: Path, out: Path, without_settings: bool = False, *, held_out: bool = False) -> dict:
    if held_out:
        evaluator_context.require()
    else:
        gate.require(workdir, "export")
    lines = [line for line in registry_lines(workdir) if line["run_id"] == run_id]
    if not lines:
        raise _refused("RUN_NOT_COUNTED", f"{run_id} is not in the registry: only a counted run is exported", run_id)
    line = lines[-1]
    partition = "held_out" if held_out else "dev"
    if line.get("partition", "dev") != partition:
        raise KitError("HELD_OUT_REFUSED", EXIT_HELD_OUT, "the export must use the run's Partition")
    if line["status"] == "refused":
        raise _refused("RUN_REFUSED", f"{run_id} was refused ({line.get('code')}): only a counted run is exported", run_id)
    if line["status"] != "counted":
        raise _refused("RUN_NOT_EXPORTABLE", f"{run_id} is a {line['kind']} run, {line['status']}: only a counted run is exported", run_id)
    preds = workdir / line["preds"]
    if not preds.exists() or hashlib.sha256(preds.read_bytes()).hexdigest() != line["preds_sha256"]:
        raise _refused("PREDS_CHANGED", f"{line['preds']} is not the file {run_id} wrote", run_id)
    with gzip.open(preds, "rt", encoding="utf-8", newline="") as handle:
        rows = [(f"{row['entity_id']}@{row['as_of']}", row["score"]) for row in csv.DictReader(handle)
                if row["window"] == partition and row["mature"] == "true"]
    mapping = {"row_id": "item_id", "y_pred": "score", "dataset_sha256": line["dataset_sha256"], "model": _model(line),
               "generated_at": line["time"], "historical_protocol": "none", "tool_use": "none"}
    if not without_settings:
        mapping["settings"] = {"kit_commit": line["kit_commit"], "run_id": run_id, "frame_digest": line["frame_digest"],
                               "candidates_compared": line["candidates_compared"]}
    scores = io.StringIO()
    writer = csv.writer(scores, lineterminator="\n")
    writer.writerow(["item_id", "score"])
    writer.writerows(rows)
    out.mkdir(parents=True, exist_ok=True)
    (out / "scores.csv").write_text(scores.getvalue(), encoding="utf-8")
    (out / "mapping.json").write_text(json.dumps(mapping, indent=2) + "\n", encoding="utf-8")
    (out / "population.json").write_text(json.dumps({"item_ids": [item_id for item_id, _ in rows]}, indent=2) + "\n", encoding="utf-8")
    return {"run_id": run_id, "items": len(rows), "out": str(out)}
