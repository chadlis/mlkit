"""The launcher on the synthetic twin: pipelines, the exploration budget, the null run and the held-out refusal. Offline; no model call."""

import io
import json
import math
import subprocess
import sys

import pytest

from mlkit import run as launcher
from twin import build, cli, export, make_twin, run, wide_lines

TUNED = '''
from pathlib import Path

FITS = Path(__file__).with_suffix(".fits")
CANDIDATES = [{"weight": 1}, {"weight": 2}, {"weight": 3}]


def fit(train, params):
    with FITS.open("a", encoding="utf-8") as handle:
        handle.write(f"{params['weight']}\\n")
    return params["weight"]


def score(model, rows):
    return [-model * row["recency_days"] + (model == 2) * row["frequency"] for row in rows]
'''

PAIR = TUNED.replace(', {"weight": 3}]', "]")

# Scores each Item by the label it saw for the same Item ID in training: at chance unless training holds the scored Items.
MEMORY = '''
def fit(train, params):
    return {row["item_id"]: row["label"] for row in train}


def score(model, rows):
    return [float(model.get(row["item_id"], 0)) for row in rows]
'''


def registry(twin):
    return [json.loads(line) for line in (twin["root"] / "experiments" / "registry.jsonl").read_text(encoding="utf-8").splitlines()]


def pipeline(twin, name, text):
    path = twin["root"] / f"{name}.py"
    path.write_text(text, encoding="utf-8")
    return path


def fits(path):
    marker = path.with_suffix(".fits")
    return marker.read_text(encoding="utf-8").split() if marker.exists() else []


@pytest.fixture
def wide(tmp_path):
    twin = make_twin(tmp_path, sheets=[("Year 2010-2011", wide_lines())])
    assert build(twin)[0] == 0
    return twin


def test_a_tuning_run_is_counted_for_every_candidate_it_compares(twin):
    assert build(twin)[0] == 0
    tuned = pipeline(twin, "tuned", TUNED)
    code, printed = run(twin, "--pipeline", tuned)
    assert code == 0, printed
    [line] = registry(twin)
    assert (line["kind"], line["status"], line["candidates_compared"]) == ("pipeline", "counted", 3)
    assert [candidate["params"] for candidate in line["candidates"]] == [{"weight": 1}, {"weight": 2}, {"weight": 3}]
    assert set(fits(tuned)) == {"1", "2", "3"}
    assert (twin["root"] / line["preds"]).exists()


def test_a_run_that_would_exceed_the_budget_exits_8_writes_a_refused_line_and_fits_nothing(twin):
    assert build(twin)[0] == 0
    assert run(twin, "--pipeline", pipeline(twin, "tuned", TUNED))[0] == 0  # 3 of the 4 comparisons
    pair = pipeline(twin, "pair", PAIR)
    code, printed = run(twin, "--pipeline", pair)
    assert (code, printed["code"]) == (8, "BUDGET_EXCEEDED")
    refused = registry(twin)[-1]
    assert (refused["status"], refused["code"]) == ("refused", "BUDGET_EXCEEDED")
    assert (refused["comparisons_spent"], refused["candidates_planned"], refused["comparisons_allowed"]) == (3, 2, 4)
    assert fits(pair) == []
    assert not (twin["root"] / "preds" / f"{refused['run_id']}.csv.gz").exists()


def test_the_null_run_on_the_synthetic_panel_scores_at_chance_and_is_not_counted_against_the_budget(wide):
    memory = pipeline(wide, "memory", MEMORY)
    for kind in (["--reference", "--null"], ["--pipeline", memory, "--null"]):
        code, printed = run(wide, *kind)
        assert code == 0, printed
    lines = registry(wide)
    assert [(line["kind"], line["status"], line["null"]["rule"]) for line in lines] == [("null", "passed", "null-hypergeometric-z@1")] * 2
    assert all(line["null"]["low"] <= line["metric"]["value"] <= line["null"]["high"] for line in lines)
    assert all(line["candidates_compared"] == 0 for line in lines)
    assert run(wide, "--pipeline", pipeline(wide, "tuned", TUNED))[0] == 0  # 3 of 4: the null runs spent nothing


def test_a_planted_leak_makes_the_null_run_stop_with_exit_3(wide, monkeypatch):
    # The plant: training at a date also holds that date's Items, whose labels the run then scores against.
    monkeypatch.setattr(launcher, "trainable", lambda earlier, at, horizon: earlier <= at)
    code, printed = run(wide, "--pipeline", pipeline(wide, "memory", MEMORY), "--null")
    assert (code, printed["code"]) == (3, "NULL_NOT_AT_CHANCE")
    [line] = registry(wide)
    assert (line["kind"], line["status"]) == ("null", "stopped")
    assert line["metric"]["value"] > line["null"]["high"]


def test_the_chance_band_is_the_hypergeometric_mean_and_three_standard_errors():
    # One date: n = 10, P = 4, k = ceil(0.5 * 10) = 5: E = 0.5, Var = 5 * 5 * 6 / (100 * 9 * 4) = 1 / 24.
    rows = [("d", 1)] * 4 + [("d", 0)] * 6 + [("e", 0)] * 3  # e has no positive: left out
    expected, low, high = launcher.chance_band(rows, 0.5)
    assert expected == 0.5
    assert abs(high - (0.5 + 3 * (1 / 24) ** 0.5)) < 1e-12 and abs(low - (0.5 - 3 * (1 / 24) ** 0.5)) < 1e-12



def test_the_chance_band_over_two_dates_divides_the_standard_error_by_the_number_of_dates():
    # d: n = 10, P = 4, k = ceil(0.3 * 10) = 3: E = 0.3, Var = 3 * 7 * 6 / (100 * 9 * 4) = 0.035.
    # e: n = 4, P = 1, k = ceil(0.3 * 4) = 2: E = 0.5, Var = 2 * 2 * 3 / (16 * 3 * 1) = 0.25.
    # D = 2: mean E = 0.4, half-width = 3 * sqrt(0.035 + 0.25) / 2 = 1.5 * sqrt(0.285) = 0.80078...
    rows = [("d", 1)] * 4 + [("d", 0)] * 6 + [("e", 1)] + [("e", 0)] * 3
    expected, low, high = launcher.chance_band(rows, 0.3)
    assert abs(expected - 0.4) < 1e-12
    assert abs(high - 1.2007808689) < 1e-9 and abs(low - (-0.4007808689)) < 1e-9


def test_a_run_refused_by_the_budget_executes_none_of_the_pipeline_s_code(twin):
    assert build(twin)[0] == 0
    marker = twin["root"] / "imported"
    greedy = pipeline(twin, "greedy", f"""
from pathlib import Path
Path({str(marker)!r}).write_text("imported")
CANDIDATES = [{{}}, {{}}, {{}}, {{}}, {{}}]


def fit(train, params):
    return None


def score(model, rows):
    return [0.0 for row in rows]
""")
    code, printed = run(twin, "--pipeline", greedy)
    assert (code, printed["code"]) == (8, "BUDGET_EXCEEDED")
    assert registry(twin)[-1]["status"] == "refused"
    assert not marker.exists()


def test_a_pipeline_whose_import_raises_is_refused_with_a_code_in_the_registry(twin):
    assert build(twin)[0] == 0
    broken = pipeline(twin, "broken", 'CANDIDATES = [{}]\nraise ValueError("not a pipeline")\n')
    done = subprocess.run([sys.executable, "-m", "mlkit.cli", "run", "--pipeline", broken, "--frame", twin["frame"], "--build", twin["build"],
                           "--workdir", twin["root"], "--json"], capture_output=True, text=True)
    assert done.returncode == 2, done.stderr
    assert json.loads(done.stdout)["code"] == "PIPELINE_INVALID"
    line = registry(twin)[-1]
    assert (line["status"], line["code"]) == ("refused", "PIPELINE_INVALID")

@pytest.mark.parametrize("args", [["--null"], [], ["--reference", "--pipeline", "x.py"]])
def test_a_run_without_exactly_one_of_reference_or_pipeline_exits_2(twin, args):
    assert build(twin)[0] == 0
    code, printed = run(twin, *args)
    assert (code, printed["code"]) == (2, "USAGE")


def test_no_path_of_the_launcher_reads_the_held_out_references_and_a_held_out_build_exits_9(twin, monkeypatch):
    done = subprocess.run([sys.executable, "-m", "mlkit.evaluator", "build", "--lock", twin["lock"], "--data-dir", twin["data"],
                           "--frame", twin["frame"], "--out", twin["build"]], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert (twin["build"] / "references-held_out.csv").exists()
    opened = []
    real_open = io.open

    def watched(file, *args, **kwargs):
        opened.append(str(file))
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(io, "open", watched)
    monkeypatch.setattr("builtins.open", watched)
    memory = pipeline(twin, "memory", MEMORY)
    for kind in (["--reference"], ["--pipeline", memory], ["--reference", "--null"], ["--pipeline", memory, "--null"]):
        code, printed = run(twin, *kind)
        assert (code, printed["code"]) == (9, "HELD_OUT_REFUSED"), kind
    assert [line["status"] for line in registry(twin)] == ["refused"] * 4
    assert opened and not [path for path in opened if "references-held_out" in path]


def test_mlkit_export_refuses_a_run_refused_by_the_budget_and_a_run_the_registry_does_not_hold_with_exit_2(twin):
    assert build(twin)[0] == 0
    assert run(twin, "--pipeline", pipeline(twin, "tuned", TUNED))[0] == 0
    assert run(twin, "--pipeline", pipeline(twin, "pair", PAIR))[0] == 8
    refused = registry(twin)[-1]["run_id"]
    assert export(twin, refused)[:1] == (2,) and export(twin, refused)[1]["code"] == "RUN_REFUSED"
    assert export(twin, "r-0099")[1]["code"] == "RUN_NOT_COUNTED"
    assert not twin["export"].exists()


def test_a_null_run_is_not_exported(wide):
    assert run(wide, "--reference", "--null")[0] == 0
    code, printed = export(wide, registry(wide)[-1]["run_id"])
    assert (code, printed["code"]) == (2, "RUN_NOT_EXPORTABLE")


def test_a_pipeline_run_is_exported_with_its_pipeline_named_in_the_mapping(twin):
    assert build(twin)[0] == 0
    assert run(twin, "--pipeline", pipeline(twin, "tuned", TUNED))[0] == 0
    line = registry(twin)[-1]
    assert export(twin, line["run_id"])[0] == 0
    mapping = json.loads((twin["export"] / "mapping.json").read_text(encoding="utf-8"))
    assert mapping["model"] == f"mlkit pipeline: {line['pipeline']}"
    assert mapping["settings"]["candidates_compared"] == 3


def test_the_kept_candidate_is_the_one_with_the_best_dev_metric_and_its_preds_carry_that_metric(twin):
    assert build(twin)[0] == 0
    assert run(twin, "--pipeline", pipeline(twin, "tuned", TUNED))[0] == 0
    line = registry(twin)[-1]
    values = [candidate["value"] for candidate in line["candidates"]]
    assert line["kept"] == values.index(max(values)) and line["metric"]["value"] == max(values)

