"""The decision log (`decisions/log.jsonl`, `kit-decision/1`), its writer `mlkit decide`, and `mlkit cite` (`kit-citation/1`). Offline; no model call.

The words files here are written for the tests and are no person's words."""

import json
import os
import subprocess
import sys
from pathlib import Path

import jsonschema
import pytest

from mlkit import decisions, evaluator, markers
from twin import cli

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = ROOT / "contracts" / "kit-decision-1"
LINE = jsonschema.Draft202012Validator(json.loads((CONTRACT / "line.schema.json").read_text(encoding="utf-8")),
                                       format_checker=jsonschema.Draft202012Validator.FORMAT_CHECKER)
CITATION = jsonschema.Draft202012Validator(json.loads((CONTRACT / "citation.schema.json").read_text(encoding="utf-8")))
PR = "https://github.com/chadlis/mlkit/pull/12@fecebc54ef2c4dd7ff086c77b268800c25631737"
WORDS = "Example words written for this test, not a person's:\n  resume, the gain was a data fix.  \n\n"


@pytest.fixture(autouse=True)
def no_process_marker(monkeypatch):
    for variable in (decisions.PROCESS_VARIABLE, markers.MARKER_VARIABLE):
        monkeypatch.setenv(variable, "")  # recorded first, so a value a test's code sets is removed after it
        monkeypatch.delenv(variable)


@pytest.fixture
def kit(tmp_path):
    """A workdir with one counted run in its registry and one stop file, as the launcher writes them."""
    (tmp_path / "experiments").mkdir()
    (tmp_path / "experiments" / "registry.jsonl").write_text(json.dumps({"run_id": "r-0001", "status": "counted"}) + "\n", encoding="utf-8")
    (tmp_path / "stops").mkdir()
    (tmp_path / "stops" / "STOP-r-0002.json").write_text(json.dumps({"id": "STOP-r-0002", "rule": "null-hypergeometric-z@1", "run": "r-0002"}),
                                                       encoding="utf-8")
    words = tmp_path / "words.txt"
    words.write_text(WORDS, encoding="utf-8")
    return {"root": tmp_path, "words": words}


def log(kit):
    path = kit["root"] / "decisions" / "log.jsonl"
    return [json.loads(text) for text in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def decide(kit, *args):
    return cli("decide", "--question", "Resume after stop STOP-r-0002?", "--option", "resume", *args, "--workdir", kit["root"])


def proxy(kit, *extra):
    return decide(kit, "--mark", "proxy", "--rule", "keep-higher-dev-score@1", "--run", "r-0001", *extra)


def human(kit, *extra):
    return decide(kit, "--mark", "human", "--words-file", kit["words"], "--stop", "STOP-r-0002", *extra)


def git(root, *args):
    done = subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid", *args], cwd=root,
                          capture_output=True, text=True, check=True)
    return done.stdout.strip()


def test_every_line_decide_writes_and_every_committed_line_validate_against_the_kit_decision_schema(kit):
    assert proxy(kit)[0] == 0
    assert human(kit, "--pull-request", PR)[0] == 0
    assert human(kit)[0] == 0
    written = log(kit)
    assert [(line["id"], line["mark"]) for line in written] == [("K-0001", "PROXY"), ("K-0002", "HUMAN"), ("K-0003", "HUMAN")]
    committed = [json.loads(text) for text in (ROOT / "decisions" / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    for line in written + committed:
        assert not list(LINE.iter_errors(line)), line


def test_a_proxy_decision_without_a_rule_or_with_words_is_refused_and_writes_nothing(kit):
    assert decide(kit, "--mark", "proxy", "--run", "r-0001")[:1] == (2,)
    assert decide(kit, "--mark", "proxy", "--run", "r-0001")[1]["code"] == "PROXY_WITHOUT_RULE"
    code, printed = proxy(kit, "--words-file", kit["words"])
    assert (code, printed["code"]) == (2, "PROXY_WITH_WORDS")
    assert log(kit) == []
    code, printed = proxy(kit)
    assert code == 0, printed
    assert log(kit)[0]["rule"] == "keep-higher-dev-score@1" and log(kit)[0]["by"] == "cli"


def test_a_human_decision_without_a_words_file_or_with_a_rule_is_refused_and_writes_nothing(kit):
    code, printed = decide(kit, "--mark", "human", "--stop", "STOP-r-0002")
    assert (code, printed["code"]) == (2, "HUMAN_WITHOUT_WORDS")
    code, printed = human(kit, "--rule", "keep-higher-dev-score@1")
    assert (code, printed["code"]) == (2, "HUMAN_WITH_RULE")
    empty = kit["root"] / "empty.txt"
    empty.write_text(" \n", encoding="utf-8")
    code, printed = decide(kit, "--mark", "human", "--words-file", empty, "--stop", "STOP-r-0002")
    assert (code, printed["code"]) == (2, "HUMAN_WITHOUT_WORDS")
    assert log(kit) == []


def test_a_human_line_holds_the_words_of_its_file_whole(kit):
    assert human(kit)[0] == 0
    [line] = log(kit)
    assert line["words"] == WORDS and "rule" not in line


def test_a_decision_must_cite_a_run_the_registry_holds_a_stop_file_or_a_pull_request_in_its_form(kit):
    assert decide(kit, "--mark", "proxy", "--rule", "keep-higher-dev-score@1")[1]["code"] == "SOURCE_MISSING"
    assert proxy(kit, "--run", "r-0009")[1]["code"] == "RUN_UNKNOWN"
    assert human(kit, "--stop", "STOP-r-0009")[1]["code"] == "STOP_UNKNOWN"
    assert human(kit, "--pull-request", "https://github.com/chadlis/mlkit/pull/12")[1]["code"] == "PULL_REQUEST_FORM"
    assert log(kit) == []


@pytest.mark.parametrize("process", ["conductor", "evaluator"])
def test_the_conductor_s_and_the_evaluator_s_processes_cannot_write_human_and_their_proxy_lines_name_them(kit, process):
    env = {**os.environ, decisions.PROCESS_VARIABLE: process}
    common = ["--question", "Resume after stop STOP-r-0002?", "--option", "resume", "--workdir", str(kit["root"]), "--json"]
    done = subprocess.run([sys.executable, "-m", "mlkit.cli", "decide", "--mark", "human", "--words-file", str(kit["words"]),
                           "--stop", "STOP-r-0002", *common], env=env, capture_output=True, text=True)
    assert (done.returncode, json.loads(done.stdout)["code"]) == (2, "HUMAN_REFUSED"), done.stdout
    assert log(kit) == []
    with pytest.raises(decisions.KitError) as refused:
        decisions.append(kit["root"], question="q", option="o", mark="HUMAN", words_file=kit["words"], source={"stop": "STOP-r-0002"}, by=process)
    assert refused.value.code == "HUMAN_REFUSED"
    done = subprocess.run([sys.executable, "-m", "mlkit.cli", "decide", "--mark", "proxy", "--rule", "keep-higher-dev-score@1",
                           "--run", "r-0001", *common], env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout
    assert [line["by"] for line in log(kit)] == [process]


def decide_in_child(kit, workdir, *source, env=None, cwd=None):
    """`mlkit decide --mark human` in a child process, as an agent's shell would run it; returns its exit, its printed object and its stderr."""
    done = subprocess.run([sys.executable, "-m", "mlkit.cli", "decide", "--mark", "human", "--words-file", str(kit["words"]), *source,
                           "--question", "q", "--option", "o", "--workdir", str(workdir), "--json"],
                          env={**os.environ, **(env or {})}, cwd=cwd, capture_output=True, text=True)
    return done.returncode, json.loads(done.stdout), done.stderr


def conductor_marker(kit, text):
    """A conductor marker file in the run directory, as the conductor writes it when its loop starts."""
    marker = kit["root"] / "experiments" / "conductor" / "c-0001.json"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(text, encoding="utf-8")
    return marker


def test_while_a_conductor_marker_in_the_run_directory_names_a_live_process_decide_refuses_human_whatever_mlkit_process_says(kit):
    conductor_marker(kit, json.dumps({"pid": os.getpid(), "start_time": "2026-11-27T00:00:00Z"}))
    for env in ({}, {decisions.PROCESS_VARIABLE: "cli"}):
        code, printed, _ = decide_in_child(kit, kit["root"], "--stop", "STOP-r-0002", env=env)
        assert (code, printed["code"]) == (2, "CONDUCTOR_RUNNING"), printed
    assert human(kit)[1]["code"] == "CONDUCTOR_RUNNING"
    assert log(kit) == []
    assert proxy(kit)[0] == 0
    assert [line["mark"] for line in log(kit)] == ["PROXY"]


def test_a_child_of_a_conductor_that_resets_mlkit_process_is_refused_human_while_the_conductor_holds_its_marker(kit, monkeypatch):
    """The process marker alone lets this child through: it drops `MLKIT_PROCESS` and reads as `cli`. The marker file in the run
    directory refuses it while the conductor's loop holds the file."""
    monkeypatch.setenv(decisions.PROCESS_VARIABLE, "conductor")
    child = ("import os, sys, subprocess; os.environ.pop(sys.argv[1]); "
             "sys.exit(subprocess.run([sys.executable, '-m', 'mlkit.cli', *sys.argv[2:]]).returncode)")
    with markers.held(kit["root"], "c-0001"):
        done = subprocess.run([sys.executable, "-c", child, decisions.PROCESS_VARIABLE, "decide", "--mark", "human", "--words-file",
                               str(kit["words"]), "--stop", "STOP-r-0002", "--question", "q", "--option", "o", "--workdir", str(kit["root"]),
                               "--json"], capture_output=True, text=True)
    assert (done.returncode, json.loads(done.stdout)["code"]) == (2, "CONDUCTOR_RUNNING"), done.stdout
    assert log(kit) == []


def test_a_child_started_in_another_directory_finds_the_conductor_s_marker_by_the_absolute_path_in_mlkit_conductor_dir(kit, tmp_path, monkeypatch):
    other = tmp_path / "elsewhere"
    other.mkdir()
    monkeypatch.chdir(kit["root"])
    with markers.held(Path("."), "c-0001"):
        code, printed, _ = decide_in_child(kit, Path("."), "--pull-request", PR, cwd=other)
    assert (code, printed["code"]) == (2, "CONDUCTOR_RUNNING"), printed
    assert not (other / "decisions").exists() and log(kit) == []


def test_a_stale_conductor_marker_whose_process_is_gone_is_reported_and_ignored(kit):
    finished = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"], capture_output=True, text=True, check=True)
    marker = conductor_marker(kit, json.dumps({"pid": int(finished.stdout), "start_time": "2026-11-27T00:00:00Z"}))
    code, printed, stderr = decide_in_child(kit, kit["root"], "--stop", "STOP-r-0002")
    assert code == 0, printed
    assert f"stale conductor marker, ignored: {marker} names a process that is gone" in stderr
    assert printed["details"]["stale_markers"] == [str(marker)]
    assert [line["mark"] for line in log(kit)] == ["HUMAN"]


@pytest.mark.parametrize("text", ["{", "[]", json.dumps({"start_time": "2026-11-27T00:00:00Z"}), json.dumps({"pid": "1"}),
                                  json.dumps({"pid": 0}), json.dumps({"pid": True})])
def test_a_conductor_marker_that_cannot_be_read_refuses_human_rather_than_being_ignored(kit, text):
    conductor_marker(kit, text)
    code, printed = human(kit)
    assert (code, printed["code"]) == (2, "CONDUCTOR_MARKER_UNREADABLE"), printed
    assert log(kit) == []


@pytest.mark.parametrize("place", ["run directory", "MLKIT_CONDUCTOR_DIR"])
@pytest.mark.parametrize("kind", ["a file", "a directory that cannot be listed"])
def test_a_marker_directory_that_is_a_file_or_cannot_be_listed_refuses_human_rather_than_reading_as_empty(kit, tmp_path, monkeypatch, place, kind):
    if place == "run directory":
        directory = kit["root"] / "experiments" / "conductor"
    else:
        directory = tmp_path / "conductor-elsewhere" / "experiments" / "conductor"
        monkeypatch.setenv(markers.MARKER_VARIABLE, str(directory))
    directory.parent.mkdir(parents=True, exist_ok=True)
    if kind == "a file":
        directory.write_text("not a directory\n", encoding="utf-8")
    else:
        directory.mkdir()
        # Root lists any directory whatever its mode, so the refusal to list it is the operating system's answer, given here.
        scandir = os.scandir

        def refused(path="."):
            if Path(path).resolve() == directory.resolve():
                raise PermissionError(13, "Permission denied", str(path))
            return scandir(path)

        monkeypatch.setattr(os, "scandir", refused)
    code, printed = human(kit)
    assert (code, printed["code"]) == (2, "CONDUCTOR_MARKER_UNREADABLE"), printed
    assert log(kit) == []


def test_the_evaluator_entry_point_marks_its_process_so_neither_it_nor_a_child_can_write_human(kit, monkeypatch):
    assert evaluator.main(["build", "--lock", str(kit["root"] / "missing.json"), "--out", str(kit["root"] / "build")]) != 0
    assert os.environ.get(decisions.PROCESS_VARIABLE) == "evaluator"
    code, printed = human(kit)
    assert (code, printed["code"]) == (2, "HUMAN_REFUSED")
    done = subprocess.run([sys.executable, "-m", "mlkit.cli", "decide", "--mark", "human", "--words-file", str(kit["words"]), "--stop", "STOP-r-0002",
                           "--question", "q", "--option", "o", "--workdir", str(kit["root"]), "--json"], capture_output=True, text=True)
    assert json.loads(done.stdout)["code"] == "HUMAN_REFUSED"
    with pytest.raises(decisions.KitError):
        decisions.enter_process("cli")
    assert log(kit) == []


def test_cite_prints_a_kit_citation_of_a_line_that_exists_at_the_cited_kit_commit_and_refuses_one_that_does_not(kit):
    git(kit["root"], "init", "-q")
    git(kit["root"], "commit", "-q", "--allow-empty", "-m", "start")
    assert proxy(kit)[0] == 0
    code, printed = cli("cite", "K-0001", "--workdir", kit["root"])
    assert (code, printed["code"]) == (2, "CITED_LINE_NOT_COMMITTED")
    git(kit["root"], "add", "decisions/log.jsonl")
    git(kit["root"], "commit", "-q", "-m", "the decision")
    code, printed = cli("cite", "K-0001", "--workdir", kit["root"])
    assert code == 0, printed
    citation = printed["details"]["citation"]
    assert not list(CITATION.iter_errors(citation))
    head = git(kit["root"], "rev-parse", "HEAD")
    assert citation == f"kit:chadlis/mlkit@{head}:decisions/log.jsonl#K-0001;mark=PROXY;level=none"
    at_commit = [json.loads(text) for text in git(kit["root"], "show", f"{head}:decisions/log.jsonl").splitlines()]
    assert [line for line in at_commit if line["id"] == "K-0001"] == log(kit)
    assert cli("cite", "K-0002", "--workdir", kit["root"])[1]["code"] == "DECISION_UNKNOWN"


@pytest.mark.parametrize(("options", "level"), [(("--pull-request", PR), "pr"), ((), "human_unverified")])
def test_cite_in_text_mode_prints_the_citation_alone(kit, options, level):
    git(kit["root"], "init", "-q")
    assert human(kit, *options)[0] == 0
    git(kit["root"], "add", "decisions/log.jsonl")
    git(kit["root"], "commit", "-q", "-m", "the decision")
    done = subprocess.run([sys.executable, "-m", "mlkit.cli", "cite", "K-0001", "--workdir", str(kit["root"])], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert done.stdout == f"kit:chadlis/mlkit@{git(kit['root'], 'rev-parse', 'HEAD')}:decisions/log.jsonl#K-0001;mark=HUMAN;level={level}\n"
    CITATION.validate(done.stdout.removesuffix("\n"))


@pytest.mark.parametrize("mark, source, level", [
    ("HUMAN", {"pull_request": PR}, "pr"),
    ("HUMAN", {"stop": "STOP-r-0002", "pull_request": PR}, "pr"),
    ("HUMAN", {"pull_request": "https://github.com/chadlis/mlkit/pull/12"}, "human_unverified"),
    ("HUMAN", {"pull_request": "http://github.com/chadlis/mlkit/pull/12@fecebc54ef2c4dd7ff086c77b268800c25631737"}, "human_unverified"),
    ("HUMAN", {"pull_request": PR + "0"}, "human_unverified"),
    ("HUMAN", {"pull_request": PR.upper()}, "human_unverified"),
    ("HUMAN", {"stop": "STOP-r-0002"}, "human_unverified"),
    ("PROXY", {"pull_request": PR}, "none"),
    ("PROXY", {"run": "r-0001"}, "none"),
])
def test_the_level_is_pr_only_for_a_human_line_citing_a_pull_request_in_the_adr_0006_form(mark, source, level):
    assert decisions.level({"mark": mark, "source": source}) == level


def test_no_line_stores_a_level(kit):
    assert proxy(kit)[0] == 0 and human(kit, "--pull-request", PR)[0] == 0
    assert all("level" not in line for line in log(kit))


def test_status_distinguishes_human_unverified_from_relayed_without_rewriting_the_log(kit):
    root = kit["root"]
    (root / "questions.yaml").write_text("phases: []\n", encoding="utf-8")
    assert human(kit)[0] == 0
    assert decide(kit, "--mark", "relayed", "--words", WORDS,
                  "--source", "https://example.org/test-comment", "--relayed-by", "Test relay")[0] == 0
    original_log = (root / decisions.LOG).read_bytes()

    code, result = cli("status", "--workdir", root, "--frame", ROOT / "frame.yaml")
    assert code == 0, result
    assert [(line["mark"], line["level"]) for line in result["details"]["decisions"]] == [
        ("HUMAN", "human_unverified"), ("RELAYED", "relayed"),
    ]
    schema = json.loads((ROOT / "contracts/kit-status-1/status.schema.json").read_text(encoding="utf-8"))
    jsonschema.validate(result["details"], schema)
    command = [sys.executable, "-m", "mlkit.cli", "status", "--workdir", str(root), "--frame", str(ROOT / "frame.yaml")]
    printed = subprocess.run(command, capture_output=True, text=True, check=True).stdout.splitlines()
    assert any(line.startswith("K-0001 human (human_unverified): ") for line in printed)
    assert any(line.startswith("K-0002 relayed: ") for line in printed)
    assert (root / decisions.LOG).read_bytes() == original_log
