"""Helpers of the end-to-end tests: the kit and Hypotrail as subprocesses, and the Hypotrail checkout of `hypotrail.pin`."""

import csv
from collections import Counter
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = Path(os.environ.get("HYPOTRAIL_CHECKOUT", ROOT / "hypotrail")).resolve() / "examples"
WORKLOAD = "online_retail_ii"


class HypotrailNotReady(Exception):
    """Hypotrail refuses `online_retail_ii` as an unknown Workload: the one expected failure until its ranking Track imports, assesses and compares."""


def kit_raw(*args, cwd: Path, env: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "mlkit.cli", *map(str, args)], cwd=cwd, capture_output=True, text=True,
                          env={**os.environ, **(env or {})})


def kit(*args, cwd: Path) -> dict:
    done = kit_raw(*args, "--json", cwd=cwd)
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
        error_code = error.get("code") or "UNSTRUCTURED_OUTPUT"
        if not isinstance(error_code, str) or not re.fullmatch(r"[A-Z][A-Z0-9_]*", error_code):
            error_code = "UNSTRUCTURED_OUTPUT"
        said = f"hypotrail {args[0]} exited {code}: {error_code}"
        if error_code == "UNKNOWN_WORKLOAD" and (error.get("details") or {}).get("workload") == WORKLOAD:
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


def stage_dev_workload(source: Path, scratch: Path) -> tuple[Path, Path]:
    """Supply the ranking CLI with an explicit, private copy of the development build."""
    metadata_path = source / "build.json"
    if metadata_path.is_symlink() or not metadata_path.is_file():
        raise ValueError("build.json must be a regular development build file")
    build_bytes = metadata_path.read_bytes()
    build = json.loads(build_bytes)
    development_files = ("items.csv", "references-dev.csv")
    if set(build["files"]) != set(development_files):
        raise ValueError("The development build must declare only items.csv and references-dev.csv")
    for name in development_files:
        path = source / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"{name} must be a regular development build file")

    scratch.mkdir(mode=0o700)
    private_build = scratch / "build"
    private_build.mkdir(mode=0o700)
    examples = scratch / "examples"
    workload = examples / WORKLOAD
    workload.mkdir(parents=True)
    for name in development_files:
        shutil.copyfile(source / name, private_build / name)
    (private_build / "build.json").write_bytes(build_bytes)

    [twin] = json.loads((ROOT / "data.lock.json").read_bytes())["sources"]
    notice = f"{twin['citation']}\nLicence: {twin['license']}\n".encode()
    (workload / "NOTICE").write_bytes(notice)
    files = {**build["files"], "build.json": {"sha256": hashlib.sha256(build_bytes).hexdigest(), "size_bytes": len(build_bytes)}}
    common = {
        "as_of": build["label_cutoff"],
        "license": twin["license"],
        "notice": "NOTICE",
        "notice_sha256": hashlib.sha256(notice).hexdigest(),
    }
    manifest = {
        "schema_version": "data-manifest/1",
        "sources": [{"dataset_id": name, **common, **metadata} for name, metadata in files.items()],
    }
    (workload / "data-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    declaration = {
        "track": "ranking",
        "horizon_days": 90,
        "question": "Does the imported score rank likely repeat purchasers?",
        "objective": "Rank customers by repeat-purchase likelihood.",
        "limitations": [],
    }
    (workload / "workload.json").write_text(json.dumps(declaration), encoding="utf-8")
    return examples, private_build


def references_problems(held: list[str], items: list[dict]) -> list[str]:
    """Count differences from one Reference per mature dev Item without publishing subject IDs."""
    expected = Counter(row["item_id"] for row in items if row["partition"] == "dev" and row["mature"] == "true")
    rows = Counter(held)
    counts = {
        "IDs with duplicate Reference rows": sum(count > 1 for count in rows.values()),
        "mature dev Items missing a Reference": len(expected - rows),
        "References outside the mature dev set": len(set(rows) - set(expected)),
    }
    return [f"{category}: {count}" for category, count in counts.items() if count]


def clone(tmp_path_factory) -> Path:
    """A scratch clone of the kit, whose commits a citation of its decision log can name."""
    work = tmp_path_factory.mktemp("kit") / "mlkit"
    subprocess.run(["git", "clone", "--quiet", str(ROOT), str(work)], check=True)
    return work


def gate_closed(work: Path) -> str:
    """Report a closed development gate, even when later phases have separate questions."""
    done = kit_raw("gate", "--json", cwd=work)
    printed = json.loads(done.stdout)
    assert done.returncode in (0, 7), printed
    return "" if {"run", "export"} <= set(printed["details"]["open"]) else printed["message"]


RULE = "keep-higher-dev-score@1"
CITATION = re.compile(r"kit:chadlis/mlkit@(?P<commit>[0-9a-f]{40}):decisions/log\.jsonl#(?P<id>K-[0-9]{4,});mark=PROXY;level=none")


def keep_higher_dev_score(control: dict, candidate: dict) -> str:
    """The rule `keep-higher-dev-score@1` of the end-to-end tests: `candidate` when the candidate run's dev metric is higher, `control`
    otherwise, a tie included."""
    return "candidate" if candidate["metric"]["value"] > control["metric"]["value"] else "control"


def git(work: Path, *args) -> str:
    done = subprocess.run(["git", "-c", "user.name=mlkit-e2e", "-c", "user.email=e2e@example.invalid", *map(str, args)], cwd=work,
                          capture_output=True, text=True, check=True)
    return done.stdout


def proxy_decision_is_cited_by_hypotrail(work: Path, study: Path, artifact: str, control: dict, candidate: dict, request_id: str) -> dict:
    """`mlkit decide --mark proxy --rule ...`, a commit of the log, `mlkit cite`, then `hypotrail decide --author proxy --source <citation>`
    on `artifact`; with the conductor's process refused a `HUMAN` line on the way. Returns the Hypotrail Decision."""
    question = f"Keep {candidate['run_id']} over {control['run_id']} after their comparison?"
    option = keep_higher_dev_score(control, candidate)
    decided = kit("decide", "--mark", "proxy", "--rule", RULE, "--question", question, "--option", option, "--run", candidate["run_id"], cwd=work)
    git(work, "add", "decisions/log.jsonl")
    git(work, "commit", "--quiet", "-m", f"{decided['id']}: the end-to-end test's PROXY decision")

    words = work / "words.txt"
    words.write_text("Example words written for this end-to-end test, not a person's: keep it.\n", encoding="utf-8")
    before = (work / "decisions" / "log.jsonl").read_bytes()
    attempt = kit_raw("decide", "--mark", "human", "--words-file", words, "--question", question, "--option", option, "--run", candidate["run_id"],
                      "--json", cwd=work, env={"MLKIT_PROCESS": "conductor"})
    assert (attempt.returncode, json.loads(attempt.stdout)["code"]) == (2, "HUMAN_REFUSED"), attempt.stdout
    assert (work / "decisions" / "log.jsonl").read_bytes() == before

    cited = kit_raw("cite", decided["id"], cwd=work)
    assert cited.returncode == 0, cited.stderr
    citation = cited.stdout.removesuffix("\n")
    parts = CITATION.fullmatch(citation)
    assert parts and parts["id"] == decided["id"], citation
    at_commit = [json.loads(text) for text in git(work, "show", f"{parts['commit']}:decisions/log.jsonl").splitlines()]
    assert [line for line in at_commit if line["id"] == decided["id"]] == [decided["line"]]

    status = hypotrail("status", "--study", study)
    decision = hypotrail("decide", "--study", study, "--author", "proxy", "--question", question, "--option", option, "--source", citation,
                         "--artifact", artifact, "--request-id", request_id, "--read-sequence", status["write_sequence"])["decision"]
    assert decision["source"].encode("utf-8") == cited.stdout.encode("utf-8").removesuffix(b"\n")
    assert decision["author"] == "proxy"
    return decision
