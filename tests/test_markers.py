"""The conductor's marker file over its loop (`mlkit.markers.held`): written when the loop starts, removed when it ends. Offline; no model call."""

import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from mlkit import decisions, markers
from twin import cli

WORDS = "Example words written for this test, not a person's.\n"


@pytest.fixture(autouse=True)
def no_process_marker(monkeypatch):
    for variable in (decisions.PROCESS_VARIABLE, markers.MARKER_VARIABLE):
        monkeypatch.setenv(variable, "")  # recorded first, so a value a test's code sets is removed after it
        monkeypatch.delenv(variable)


@pytest.fixture
def root(tmp_path):
    (tmp_path / "words.txt").write_text(WORDS, encoding="utf-8")
    return tmp_path


def human(root):
    return cli("decide", "--mark", "human", "--words-file", root / "words.txt", "--question", "q", "--option", "o",
               "--pull-request", "https://github.com/chadlis/mlkit/pull/12@fecebc54ef2c4dd7ff086c77b268800c25631737", "--workdir", root)


def found(root):
    return sorted((root / "experiments" / "conductor").glob("*.json"))


def test_the_marker_names_this_process_while_the_loop_runs_and_is_removed_when_the_loop_ends_on_an_error(root):
    with pytest.raises(RuntimeError):
        with markers.held(root, "c-0001") as marker:
            assert found(root) == [marker] == [root / "experiments" / "conductor" / "c-0001.json"]
            assert json.loads(marker.read_text(encoding="utf-8"))["pid"] == os.getpid()
            assert human(root)[1]["code"] == "CONDUCTOR_RUNNING"
            raise RuntimeError("the loop failed")
    assert found(root) == []
    # The loop is over and its marker gone: an unmarked process writes HUMAN again.
    assert human(root)[0] == 0


def test_a_conductor_sent_sigterm_mid_loop_removes_its_marker_and_exits_143(root):
    loop = ("import sys, time; from pathlib import Path; from mlkit import markers\n"
            "with markers.held(Path(sys.argv[1]), 'c-0001'):\n"
            "    print('looping', flush=True)\n"
            "    time.sleep(60)\n")
    process = subprocess.Popen([sys.executable, "-c", loop, str(root)], stdout=subprocess.PIPE, text=True)
    try:
        assert process.stdout.readline() == "looping\n"
        assert found(root) == [root / "experiments" / "conductor" / "c-0001.json"]
        process.send_signal(signal.SIGTERM)
        process.wait(timeout=30)
    finally:
        process.kill()
        process.stdout.close()
    assert (process.returncode, found(root)) == (128 + signal.SIGTERM, [])
