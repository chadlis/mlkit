"""The stops (`docs/design.md`, section 6): a fired stop rule writes `stops/STOP-<run>.json`; a stop stays open until a `HUMAN`
line of the decision log cites it in `source.stop`."""

import datetime as dt
import json
from pathlib import Path

from mlkit import decisions

STOPS = decisions.STOPS


def fire(workdir: Path, run_id: str, rule: str, code: str, message: str) -> str:
    stop_id = f"STOP-{run_id}"
    path = workdir / STOPS / f"{stop_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    stop = {"id": stop_id, "rule": rule, "run": run_id, "time": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "code": code, "message": message}
    path.write_text(json.dumps(stop, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return stop_id


def open_records(workdir: Path) -> list[dict]:
    resumed = {line["source"].get("stop") for line in decisions.lines(workdir) if line["mark"] == "HUMAN"}
    fired = [json.loads(path.read_text(encoding="utf-8")) for path in (workdir / STOPS).glob("STOP-*.json")]
    return sorted((stop for stop in fired if stop["id"] not in resumed), key=lambda stop: stop["id"])


def open_stops(workdir: Path) -> list[str]:
    return [stop["id"] for stop in open_records(workdir)]
