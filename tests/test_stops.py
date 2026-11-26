"""The stops (`docs/design.md`, section 6): a fired stop rule exits 3 and writes `stops/STOP-<run>.json`, and an open stop blocks every run
with exit 5 until a `HUMAN` decision cites it. Offline; no model call. The words file is written for the test and is no person's words."""

import json

import pytest

from mlkit import decisions
from mlkit import run as launcher
from test_launcher import MEMORY, pipeline, registry
from twin import build, cli, make_twin, run, wide_lines


@pytest.fixture(autouse=True)
def no_process_marker(monkeypatch):
    monkeypatch.setenv(decisions.PROCESS_VARIABLE, "")
    monkeypatch.delenv(decisions.PROCESS_VARIABLE)


@pytest.fixture
def wide(tmp_path):
    twin = make_twin(tmp_path, sheets=[("Year 2010-2011", wide_lines())])
    assert build(twin)[0] == 0
    return twin


def decide(twin, stop, *mark):
    return cli("decide", "--question", f"Resume after stop {stop}?", "--option", "resume", "--stop", stop, *mark, "--workdir", twin["root"])


def words(twin):
    path = twin["root"] / "words.txt"
    path.write_text("Example words written for this test, not a person's: resume.\n", encoding="utf-8")
    return path


def test_a_fired_stop_exits_3_and_writes_its_file_the_next_run_exits_5_a_proxy_decision_does_not_resume_it_and_a_human_one_does(wide, monkeypatch):
    with monkeypatch.context() as plant:
        # The plant: training at a date also holds that date's Items, so the null run learns its labels and stops.
        plant.setattr(launcher, "trainable", lambda earlier, at, horizon: earlier <= at)
        code, printed = run(wide, "--pipeline", pipeline(wide, "memory", MEMORY), "--null")
    assert (code, printed["code"]) == (3, "NULL_NOT_AT_CHANCE")
    stop = json.loads((wide["root"] / "stops" / "STOP-r-0001.json").read_text(encoding="utf-8"))
    assert (stop["id"], stop["rule"], stop["run"], stop["code"]) == ("STOP-r-0001", "null-hypergeometric-z@1", "r-0001", "NULL_NOT_AT_CHANCE")
    assert printed["details"]["stop"] == "STOP-r-0001"

    code, printed = run(wide, "--reference")
    assert (code, printed["code"]) == (5, "STOP_OPEN")
    assert printed["details"]["open_stops"] == ["STOP-r-0001"]
    assert (registry(wide)[-1]["status"], registry(wide)[-1]["code"]) == ("refused", "STOP_OPEN")
    assert not (wide["root"] / "preds" / f"{registry(wide)[-1]['run_id']}.csv.gz").exists()

    assert decide(wide, "STOP-r-0001", "--mark", "proxy", "--rule", "resume-after-stop@1")[0] == 0
    assert run(wide, "--reference")[:1] == (5,)

    assert decide(wide, "STOP-r-0001", "--mark", "human", "--words-file", words(wide))[0] == 0
    code, printed = run(wide, "--reference")
    assert code == 0, printed
    assert registry(wide)[-1]["status"] == "counted"


def test_a_human_decision_that_cites_another_stop_leaves_this_one_open(wide, monkeypatch):
    with monkeypatch.context() as plant:
        plant.setattr(launcher, "trainable", lambda earlier, at, horizon: earlier <= at)
        assert run(wide, "--pipeline", pipeline(wide, "memory", MEMORY), "--null")[0] == 3
    other = {"id": "STOP-r-0099", "rule": "null-hypergeometric-z@1", "run": "r-0099"}
    (wide["root"] / "stops" / "STOP-r-0099.json").write_text(json.dumps(other), encoding="utf-8")
    assert decide(wide, "STOP-r-0099", "--mark", "human", "--words-file", words(wide))[0] == 0
    code, printed = run(wide, "--reference")
    assert (code, printed["details"].get("open_stops")) == (5, ["STOP-r-0001"])


def test_a_pipeline_whose_candidates_change_between_the_check_and_the_fit_stops_with_exit_3(wide):
    grown = pipeline(wide, "grown", '''
CANDIDATES = [{}]
CANDIDATES.append({})


def fit(train, params):
    return None


def score(model, rows):
    return [0.0 for row in rows]
''')
    code, printed = run(wide, "--pipeline", grown)
    assert (code, printed["code"]) == (3, "CANDIDATES_CHANGED")
    [line] = registry(wide)
    assert (line["status"], line["code"]) == ("stopped", "CANDIDATES_CHANGED")
    stop = json.loads((wide["root"] / "stops" / "STOP-r-0001.json").read_text(encoding="utf-8"))
    assert (stop["rule"], stop["run"]) == ("candidates-unchanged@1", "r-0001")
    assert not (wide["root"] / "preds" / "r-0001.csv.gz").exists()
