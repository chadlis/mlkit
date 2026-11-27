"""The stops (`docs/design.md`, section 6): a fired stop rule exits 3 and writes `stops/STOP-<run>.json`, and an open stop blocks every run
with exit 5 until a `HUMAN` decision cites it. Offline; no model call. The words file is written for the test and is no person's words."""

import json
from pathlib import Path

import pytest

from mlkit import decisions
from mlkit import frame as frames
from mlkit import run as launcher
from test_launcher import MEMORY, PAIR, pipeline, registry
from twin import build, cli, make_twin, run, wide_lines


ROOT = Path(__file__).resolve().parents[1]

# On the wide twin, ranking the even customers first beats the recency rule: they are the positives of 2011-01-01.
BETTER = """
def fit(train, params):
    return None


def score(model, rows):
    return [float(int(row["entity_id"]) % 2 == 0) for row in rows]
"""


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


def frame_with(twin, old, new):
    text = twin["frame"].read_text(encoding="utf-8")
    assert old in text
    twin["frame"].write_text(text.replace(old, new), encoding="utf-8")
    assert build(twin)[0] == 0


def test_too_good_compares_the_mean_recall_with_the_mean_ceiling_and_the_reference_of_the_real_build_is_below_it():
    # The proxy's measurements on the real dev build: the reference scores 0.161 and the ceiling is 0.238.
    assert launcher.too_good(0.161, 0.238, 0.95) is False
    assert launcher.too_good(0.95 * 0.238, 0.238, 0.95) is True
    # Per date with a positive, the ceiling is min(1, k / P): here k = 5, P = 4, then k = 2, P = 4.
    rows = [("d", 1)] * 4 + [("d", 0)] * 6 + [("e", 1)] * 4
    assert launcher.ceiling(rows, 0.5) == (1 + 2 / 4) / 2


def test_a_run_that_scores_at_its_ceiling_fires_the_too_good_stop(wide, monkeypatch):
    with monkeypatch.context() as plant:
        # The plant: training at a date also holds that date's Items, so the run scores the labels it was trained on.
        plant.setattr(launcher, "trainable", lambda earlier, at, horizon: earlier <= at)
        code, printed = run(wide, "--pipeline", pipeline(wide, "memory", MEMORY))
    assert (code, printed["code"]) == (3, "TOO_GOOD")
    stop = json.loads((wide["root"] / "stops" / "STOP-r-0001.json").read_text(encoding="utf-8"))
    assert (stop["rule"], stop["run"]) == ("too-good@1", "r-0001")
    line = registry(wide)[-1]
    assert (line["status"], line["stop"]) == ("counted", "STOP-r-0001") and line["metric"]["value"] / line["ceiling"] >= 0.95
    assert run(wide, "--reference")[:1] == (5,)


def test_the_too_good_threshold_comes_from_the_frame(wide, monkeypatch):
    frame_with(wide, "recall_over_ceiling: 0.95", "recall_over_ceiling: 1.01")
    monkeypatch.setattr(launcher, "trainable", lambda earlier, at, horizon: earlier <= at)
    code, printed = run(wide, "--pipeline", pipeline(wide, "memory", MEMORY))
    assert code == 0, printed


def test_three_counted_runs_without_a_gain_over_the_best_fire_the_stagnation_stop(wide):
    frame_with(wide, "exploration_comparisons: 4", "exploration_comparisons: 10")
    for _ in range(3):
        code, printed = run(wide, "--reference")
        assert code == 0, printed
    code, printed = run(wide, "--reference")
    assert (code, printed["code"]) == (3, "STAGNATION")
    stop = json.loads((wide["root"] / "stops" / "STOP-r-0004.json").read_text(encoding="utf-8"))
    assert stop["rule"] == "stagnation@1"
    assert registry(wide)[-1]["status"] == "counted"


def test_a_gain_of_at_least_the_frame_s_minimum_resets_the_stagnation_count(wide):
    frame_with(wide, "exploration_comparisons: 4", "exploration_comparisons: 10")
    for _ in range(3):
        assert run(wide, "--reference")[0] == 0
    better = pipeline(wide, "better", BETTER)
    code, printed = run(wide, "--pipeline", better)
    assert code == 0, printed
    assert registry(wide)[-1]["metric"]["value"] >= registry(wide)[0]["metric"]["value"] + 0.005


def test_a_run_that_spends_the_last_comparison_of_the_budget_fires_the_budget_reached_stop(wide):
    frame_with(wide, "exploration_comparisons: 4", "exploration_comparisons: 2")
    code, printed = run(wide, "--pipeline", pipeline(wide, "pair", PAIR))
    assert (code, printed["code"]) == (3, "BUDGET_REACHED")
    stop = json.loads((wide["root"] / "stops" / "STOP-r-0001.json").read_text(encoding="utf-8"))
    assert stop["rule"] == "budget-reached@1"
    assert registry(wide)[-1]["status"] == "counted"
    assert run(wide, "--reference")[:1] == (5,)


def test_the_committed_frame_holds_the_proxy_s_stop_thresholds_and_stays_a_proposal():
    values = frames.load(ROOT / "frame.yaml").values
    assert values["status"] == "proposal"
    assert values["stops"] == {"too_good": {"recall_over_ceiling": 0.95}, "stagnation": {"runs": 3, "min_gain": 0.005}, "budget_reached": True}
