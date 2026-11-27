"""The D-215 relay and its development gate use quoted fixture text only."""

import json
import os
import subprocess
import sys
from pathlib import Path

import jsonschema
import pytest
import yaml

from mlkit import decisions, markers
from mlkit.cli import main
from twin import cli

ROOT = Path(__file__).resolve().parents[1]
COMMENT_URL = "https://github.com/chadlis/hypotrail/issues/75#issuecomment-123456"
QUOTED = "  Example approval written for this test.\r\nKeep these words verbatim.  "
QUESTION = "Is the development scope accepted?"


@pytest.fixture(autouse=True)
def no_process_marker(monkeypatch):
    for variable in (decisions.PROCESS_VARIABLE, markers.MARKER_VARIABLE):
        monkeypatch.setenv(variable, "")
        monkeypatch.delenv(variable)


def relay(root, *args):
    return cli("decide", "--workdir", root, "--mark", "relayed", "--question", QUESTION,
               "--option", "accept", "--relayed-by", "Test relay", *args)


def configure_gate(root, decision_id):
    questions = {"phases": [
        {"phase": "framing", "opens": ["run", "export"], "questions": [
            {"id": "framing-example", "text": QUESTION, "blocking": True},
        ]},
        {"phase": "evaluation", "opens": ["evaluate"], "questions": [
            {"id": "evaluation-example", "text": "Is evaluation accepted?", "blocking": True},
        ]},
    ]}
    (root / "questions.yaml").write_text(yaml.safe_dump(questions), encoding="utf-8")
    (root / "answers.yaml").write_text(yaml.safe_dump({
        "answers": [{"question": "framing-example", "decision": decision_id}],
    }), encoding="utf-8")


def read_gate(root):
    return cli("gate", "--workdir", root, "--questions", root / "questions.yaml", "--answers", root / "answers.yaml")

@pytest.mark.parametrize(("args", "expected"), [
    (["--words", " \n ", "--source", COMMENT_URL], "RELAYED_WITHOUT_WORDS"),
    (["--words", QUOTED], "RELAYED_WITHOUT_SOURCE"),
    (["--words", QUOTED, "--source", "http://example.org/quote"], "RELAYED_SOURCE_FORM"),
    (["--words", QUOTED, "--source", "https:///quote"], "RELAYED_SOURCE_FORM"),
    (["--words", QUOTED, "--source", "https://owner:secret@example.org/quote"], "RELAYED_SOURCE_FORM"),
    (["--words", QUOTED, "--source", COMMENT_URL, "--relayed-by", " "], "RELAYED_WITHOUT_RELAY"),
    (["--words", QUOTED, "--source", COMMENT_URL, "--rule", "made-up@1"], "RELAYED_WITH_LEGACY_OPTIONS"),
])
def test_a_malformed_relay_is_refused_before_any_log_write(tmp_path, args, expected):
    code, result = relay(tmp_path, *args)
    assert (code, result["code"]) == (2, expected)
    assert not (tmp_path / decisions.LOG).exists()


def test_a_relay_preserves_words_and_source_and_uses_its_fixed_rule(tmp_path):
    code, result = relay(tmp_path, "--words", QUOTED, "--source", COMMENT_URL)
    assert code == 0, result
    [line] = decisions.lines(tmp_path)
    assert line == result["details"]["line"]
    assert {name: line[name] for name in ("mark", "words", "source", "relayed_by", "rule")} == {
        "mark": "RELAYED", "words": QUOTED, "source": COMMENT_URL,
        "relayed_by": "Test relay", "rule": "owner-relayed@1",
    }
    assert decisions.level(line) == "relayed"
    schema = json.loads((ROOT / "contracts/kit-decision-1/line.schema.json").read_text())
    jsonschema.validate(line, schema)


@pytest.mark.parametrize("process", ["conductor", "evaluator"])
def test_relay_is_refused_by_marked_processes(tmp_path, process):
    argv = ("--json", "--workdir", str(tmp_path), "--mark", "relayed", "--question", QUESTION, "--option", "accept",
            "--relayed-by", "Test relay", "--words", QUOTED, "--source", COMMENT_URL)
    done = subprocess.run([sys.executable, "-m", "mlkit.cli", "decide", *argv],
                          env={**os.environ, decisions.PROCESS_VARIABLE: process}, capture_output=True, text=True, check=False)
    assert (done.returncode, json.loads(done.stdout)["code"]) == (2, "RELAYED_REFUSED")
    assert not (tmp_path / decisions.LOG).exists()


def test_relay_is_refused_while_a_conductor_marker_is_live(tmp_path, monkeypatch):
    monkeypatch.setenv(decisions.PROCESS_VARIABLE, "cli")
    with markers.held(tmp_path, "c-relay"):
        code, result = relay(tmp_path, "--words", QUOTED, "--source", COMMENT_URL)
    assert (code, result["code"]) == (2, "CONDUCTOR_RUNNING")
    assert not (tmp_path / decisions.LOG).exists()


def test_a_relayed_answer_opens_run_and_export_and_status_shows_its_mark(tmp_path, capsys):
    code, written = relay(tmp_path, "--words", QUOTED, "--source", COMMENT_URL)
    assert code == 0, written
    configure_gate(tmp_path, written["details"]["id"])

    code, state = read_gate(tmp_path)
    gate = state["details"]
    assert (code, gate["phase"], gate["open"]) == (7, "evaluation", ["run", "export"])
    assert gate["answers"] == [{
        "question": "framing-example", "decision": "K-0001", "mark": "RELAYED", "counted": True,
    }]
    code, result = cli("status", "--workdir", tmp_path, "--frame", ROOT / "frame.yaml")
    assert code == 0, result
    assert result["details"]["gate"]["answers"] == gate["answers"]
    schema = json.loads((ROOT / "contracts/kit-status-1/status.schema.json").read_text())
    jsonschema.validate(result["details"], schema)
    [line] = result["details"]["decisions"]
    assert (line["mark"], line["level"]) == ("RELAYED", "relayed")
    assert QUOTED not in json.dumps(result)
    assert main(["status", "--workdir", str(tmp_path), "--frame", str(ROOT / "frame.yaml")]) == 0
    printed = capsys.readouterr().out
    assert "framing-example" in printed and "relayed" in printed.lower() and "human" not in printed.lower()


def test_the_gate_reports_a_proxy_mark_without_counting_it(tmp_path):
    (tmp_path / "experiments").mkdir()
    (tmp_path / "experiments" / "registry.jsonl").write_text('{"run_id":"r-0001"}\n', encoding="utf-8")
    code, result = cli("decide", "--workdir", tmp_path, "--mark", "proxy", "--question", QUESTION,
                       "--option", "accept", "--run", "r-0001", "--rule", "fixture@1")
    assert code == 0, result
    configure_gate(tmp_path, result["details"]["id"])
    code, state = read_gate(tmp_path)
    assert (code, state["details"]["open"]) == (7, [])
    [answer] = state["details"]["answers"]
    assert (answer["mark"], answer["counted"]) == ("PROXY", False)


def test_a_manual_log_entry_with_no_valid_relay_provenance_does_not_open_the_gate(tmp_path):
    configure_gate(tmp_path, "K-0001")
    (tmp_path / decisions.LOG).parent.mkdir()
    forged = {"id": "K-0001", "question": QUESTION, "mark": "RELAYED", "words": QUOTED}
    (tmp_path / decisions.LOG).write_text(json.dumps(forged) + "\n", encoding="utf-8")
    code, state = read_gate(tmp_path)
    assert (code, state["details"]["open"]) == (7, [])
    [answer] = state["details"]["answers"]
    assert (answer["mark"], answer["counted"], answer["why"]) == ("RELAYED", False, "invalid relayed decision")
