"""Rules on the committed files: the twin's lock, the end-to-end workflow and its pin, and no raw data. Offline; no model call."""

import ast
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def tracked():
    return subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()


def test_the_lock_names_the_public_twin_with_its_archive_and_file_digests():
    [source] = json.loads((ROOT / "data.lock.json").read_text(encoding="utf-8"))["sources"]
    assert source["download_url"] == "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
    assert source["doi"] == "10.24432/C5CG6D" and source["license"] == "CC-BY-4.0"
    assert all(re.fullmatch(r"[0-9a-f]{64}", source[key]) for key in ("archive_sha256", "sha256"))


def test_no_raw_data_is_committed():
    assert not [path for path in tracked() if path.startswith("data/") or path.endswith((".xlsx", ".zip", ".csv.gz"))]


def test_the_end_to_end_workflow_runs_the_e2e_tests_against_the_pinned_hypotrail_and_passes_no_secret():
    text = (ROOT / ".github" / "workflows" / "e2e.yml").read_text(encoding="utf-8")
    workflow = yaml.safe_load(text)
    triggers = workflow[True]  # YAML reads the key `on` as true
    assert set(triggers) == {"pull_request", "push", "workflow_dispatch"} and triggers["push"] == {"branches": ["main"]}
    assert "hypotrail_ref" in triggers["workflow_dispatch"]["inputs"]
    assert "secrets." not in text
    steps = [step for job in workflow["jobs"].values() for step in job["steps"]]
    [checkout] = [step for step in steps if step.get("with", {}).get("repository") == "chadlis/hypotrail"]
    [pin] = [step for step in steps if step.get("id") == "pin"]
    assert "hypotrail.pin" in pin["run"] and "HYPOTRAIL_REF" in pin["run"]
    assert checkout["with"]["path"] == "hypotrail" and checkout["with"]["ref"] == "${{ steps.pin.outputs.ref }}"
    runs = "\n".join(step.get("run", "") for step in steps)
    assert "uv pip install ./hypotrail" in runs and "mlkit fetch" in runs and "pytest tests/e2e" in runs
    assert re.fullmatch(r"[0-9a-f]{40}\n", (ROOT / "hypotrail.pin").read_text(encoding="utf-8"))


def test_each_native_ranking_end_to_end_test_requires_actual_success(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tests" / "e2e"))
    for name in ("test_dev_end_to_end.py", "test_references.py"):
        spec = importlib.util.spec_from_file_location(name[:-3], ROOT / "tests" / "e2e" / name)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        marks = getattr(module, "pytestmark", [])
        marks = marks if isinstance(marks, list) else [marks]
        assert not {mark.name for mark in marks} & {"skip", "skipif", "xfail"}, name


def test_no_committed_code_imports_a_model_client():
    code = [ROOT / path for path in tracked() if path.endswith(".py")]
    assert code and not [path for path in code if re.search(r"^\s*(import|from)\s+(anthropic|openai)\b", path.read_text(encoding="utf-8"), re.M)]


def test_runtime_imports_only_approved_dependencies():
    allowed = sys.stdlib_module_names | {"mlkit", "yaml"}
    package = ROOT / "src" / "mlkit"
    tabular = {
        package / "build.py": {"pandas"},
        package / "baselines.py": {"pandas", "skrub"},
        package / "data_report.py": {"pandas", "skrub"},
        package / "diagnostics.py": {"pandas", "sklearn"},
        package / "evaluator_job.py": {"jsonschema"},
    }
    forbidden = []
    for path in sorted((ROOT / "src").rglob("*.py")):
        allowed_here = allowed | tabular.get(path, set())
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                modules = [node.module]
            else:
                continue
            for module in modules:
                if module.partition(".")[0] not in allowed_here:
                    forbidden.append((str(path.relative_to(ROOT)), node.lineno, module))
    assert not forbidden


def test_a_failed_download_is_its_own_blocked_job_and_the_end_to_end_job_is_then_skipped():
    jobs = yaml.safe_load((ROOT / ".github" / "workflows" / "e2e.yml").read_text(encoding="utf-8"))["jobs"]
    assert set(jobs) == {"fetch", "gate", "e2e"} and jobs["e2e"]["needs"] == "fetch"
    fetch_runs = "\n".join(step.get("run", "") for step in jobs["fetch"]["steps"])
    assert "mlkit fetch" in fetch_runs and "blocked: UCI download failed" in fetch_runs and "exit 1" in fetch_runs
    assert not [step for step in jobs["fetch"]["steps"] if step.get("continue-on-error")]
    e2e_runs = "\n".join(step.get("run", "") for step in jobs["e2e"]["steps"])
    assert "pytest tests/e2e" in e2e_runs and "pytest" not in fetch_runs


def test_a_closed_phase_is_a_green_job_with_a_blocked_warning_and_one_answers_file():
    jobs = yaml.safe_load((ROOT / ".github" / "workflows" / "e2e.yml").read_text(encoding="utf-8"))["jobs"]
    runs = "\n".join(step.get("run", "") for step in jobs["gate"]["steps"])
    notice = "blocked: the current phase awaits owner answers"
    assert "mlkit gate" in runs and f"::warning::{notice}" in runs and f'echo "{notice}" >> "$GITHUB_STEP_SUMMARY"' in runs
    # A closed gate (exit 7) is a notice, not a failure; any other refusal of `mlkit gate` still fails the job.
    assert '"$code" -eq 7' in runs and 'exit "$code"' in runs and "exit 1" not in runs
    assert "needs" not in jobs["gate"] and not [step for step in jobs["gate"]["steps"] if step.get("continue-on-error")]
    assert "gate" not in str(jobs["e2e"].get("needs"))
    answers = [path for path in tracked() if path.endswith(("answers.yaml", "answers.yml"))]
    assert answers == ["answers.yaml"]
