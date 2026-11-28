"""The gate (`questions.yaml`, `answers.yaml`, `mlkit gate`): it counts owner answers with a valid `HUMAN` or `RELAYED` line. Offline; no model call.

The questions here are the test's, and the words file is written for the test and is no person's words."""

import json
import shutil
from pathlib import Path

import pytest
import yaml

from mlkit import decisions
from twin import build, cli, export, make_twin, run

QUESTIONS = {
    "phases": [
        {"phase": "framing", "opens": ["build"], "questions": [
            {"id": "framing-task", "text": "Is the task of frame.yaml the one the twin carries?", "blocking": True},
            {"id": "framing-note", "text": "Anything to add to the frame?", "blocking": False},
        ]},
        {"phase": "data", "opens": ["run"], "questions": [
            {"id": "data-cleaning", "text": "Are the cleaning rules of the build kept?", "blocking": True},
        ]},
    ],
}


@pytest.fixture(autouse=True)
def no_process_marker(monkeypatch):
    monkeypatch.setenv(decisions.PROCESS_VARIABLE, "")
    monkeypatch.delenv(decisions.PROCESS_VARIABLE)


@pytest.fixture
def kit(tmp_path):
    (tmp_path / "questions.yaml").write_text(yaml.safe_dump(QUESTIONS, sort_keys=False), encoding="utf-8")
    (tmp_path / "experiments").mkdir()
    (tmp_path / "experiments" / "registry.jsonl").write_text(json.dumps({"run_id": "r-0001", "status": "counted"}) + "\n", encoding="utf-8")
    words = tmp_path / "words.txt"
    words.write_text("Example words written for this test, not a person's: yes.\n", encoding="utf-8")
    return {"root": tmp_path, "words": words}


def gate(kit):
    return cli("gate", "--questions", kit["root"] / "questions.yaml", "--answers", kit["root"] / "answers.yaml", "--workdir", kit["root"])


def answer(kit, question_id, mark, example=False):
    text = next(q["text"] for phase in QUESTIONS["phases"] for q in phase["questions"] if q["id"] == question_id)
    by_mark = ["--mark", "human", "--words-file", kit["words"]] if mark == "HUMAN" else ["--mark", "proxy", "--rule", "framing-proxy@1"]
    code, printed = cli("decide", "--question", text, "--option", "yes", "--run", "r-0001", *by_mark, "--workdir", kit["root"])
    assert code == 0, printed
    path = kit["root"] / "answers.yaml"
    answers = yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {"answers": []}
    answers["answers"].append({"question": question_id, "decision": printed["details"]["id"], **({"example": True} if example else {})})
    path.write_text(yaml.safe_dump(answers, sort_keys=False), encoding="utf-8")


def test_a_blocking_question_without_an_answer_exits_7_and_opens_nothing(kit):
    code, printed = gate(kit)
    assert (code, printed["code"]) == (7, "GATE_BLOCKED")
    assert (printed["details"]["phase"], printed["details"]["blocking"], printed["details"]["open"]) == ("framing", ["framing-task"], [])


def test_a_proxy_answer_or_an_example_answer_opens_nothing_and_the_gate_still_exits_7(kit):
    answer(kit, "framing-task", "PROXY")
    answer(kit, "framing-task", "HUMAN", example=True)
    code, printed = gate(kit)
    assert (code, printed["code"]) == (7, "GATE_BLOCKED")
    assert (printed["details"]["blocking"], printed["details"]["open"]) == (["framing-task"], [])
    assert [(item["decision"], item["counted"]) for item in printed["details"]["answers"]] == [("K-0001", False), ("K-0002", False)]


def test_a_human_answer_opens_its_phase_s_commands_and_the_gate_moves_to_the_next_phase(kit):
    answer(kit, "framing-task", "HUMAN")
    code, printed = gate(kit)
    assert (code, printed["details"]["phase"], printed["details"]["blocking"], printed["details"]["open"]) == (7, "data", ["data-cleaning"], ["build"])
    answer(kit, "data-cleaning", "HUMAN")
    code, printed = gate(kit)
    assert code == 0, printed
    assert (printed["details"]["phase"], printed["details"]["blocking"], printed["details"]["open"]) == (None, [], ["build", "run"])


def test_a_human_line_that_answers_another_question_is_not_counted(kit):
    answer(kit, "data-cleaning", "HUMAN")
    answers = yaml.safe_load((kit["root"] / "answers.yaml").read_text(encoding="utf-8"))
    answers["answers"][0]["question"] = "framing-task"
    (kit["root"] / "answers.yaml").write_text(yaml.safe_dump(answers), encoding="utf-8")
    assert gate(kit)[1]["details"]["blocking"] == ["framing-task"]


def test_an_answer_that_names_no_line_of_the_log_is_not_counted(kit):
    (kit["root"] / "answers.yaml").write_text(yaml.safe_dump({"answers": [{"question": "framing-task", "decision": "K-0042"}]}), encoding="utf-8")
    code, printed = gate(kit)
    assert (code, printed["details"]["blocking"]) == (7, ["framing-task"])


def test_a_missing_questions_file_is_invalid_input(kit):
    (kit["root"] / "questions.yaml").unlink()
    assert gate(kit)[:1] == (2,) and gate(kit)[1]["code"] == "QUESTIONS_MISSING"


ROOT = Path(__file__).resolve().parents[1]


def test_the_committed_gate_holds_ten_blocking_questions_and_only_target_and_evaluation_open_commands():
    phases = yaml.safe_load((ROOT / "questions.yaml").read_text(encoding="utf-8"))["phases"]
    assert [phase["phase"] for phase in phases] == ["framing", "data", "target", "modelling", "evaluation"]
    questions = [question for phase in phases for question in phase["questions"]]
    assert {question["id"] for question in questions if not question["blocking"]} == {"training-fold-report"}
    assert sum(question["blocking"] for question in questions) == 10
    assert len({question["id"] for question in questions}) == len(questions) == 11
    target = next(phase for phase in phases if phase["phase"] == "target")
    assert [question["id"] for question in target["questions"]] == ["target-label", "leakage-ratio", "training-only-dates"]
    assert {phase["phase"]: phase.get("opens", []) for phase in phases} == {
        "framing": [], "data": [], "target": ["run", "export"], "modelling": [], "evaluation": ["evaluate"]}
def test_the_committed_answers_open_evaluate_alongside_run_and_export():
    from mlkit.gate import state

    metadata = state(ROOT / "questions.yaml", ROOT / "answers.yaml", ROOT)
    assert metadata["open"] == ["run", "export", "evaluate"]
    assert metadata["phase"] is None
    assert metadata["blocking"] == []
    assert [item["question"] for item in metadata["answers"]] == [
        "framing-task", "framing-metric", "data-cleaning", "target-label", "leakage-ratio",
        "training-fold-report", "training-only-dates", "modelling-budget-and-stops",
        "evaluation-held-out-dates", "evaluation-single-reading", "evaluation-acceptance-rule",
    ]
    log = {line["id"]: line for line in decisions.lines(ROOT)}
    for answer in metadata["answers"]:
        assert answer["counted"] is True
        decision = log[answer["decision"]]
        assert decision["mark"] == "RELAYED"
        question = answer["question"]
        if question.startswith(("modelling-", "evaluation-")):
            source_id = 7235501369
        elif question.startswith("training-"):
            source_id = 7225276774
        else:
            source_id = 7223332432
        assert decision["source"] == f"https://github.com/chadlis/hypotrail/issues/75#issuecomment-{source_id}"
        assert decision["rule"] == "owner-relayed@1"


def test_training_only_date_policy_blocks_both_development_commands_without_its_own_answer(tmp_path):
    from mlkit.gate import state

    answers = yaml.safe_load((ROOT / "answers.yaml").read_text(encoding="utf-8"))
    answers["answers"] = [answer for answer in answers["answers"] if answer["question"] != "training-only-dates"]
    path = tmp_path / "answers.yaml"
    path.write_text(yaml.safe_dump(answers), encoding="utf-8")
    metadata = state(ROOT / "questions.yaml", path, ROOT)
    assert (metadata["phase"], metadata["blocking"], metadata["open"]) == ("target", ["training-only-dates"], [])


def test_when_development_answers_are_missing_run_and_export_exit_7_and_fetch_build_gate_and_decide_do_not(tmp_path):
    twin = make_twin(tmp_path)
    shutil.copy(ROOT / "questions.yaml", tmp_path / "questions.yaml")
    (tmp_path / "answers.yaml").write_text("answers: []\n", encoding="utf-8")
    assert build(twin)[0] == 0
    code, printed = run(twin, "--reference")
    assert (code, printed["code"], printed["details"].get("phase")) == (7, "GATE_BLOCKED", "framing")
    [line] = [json.loads(text) for text in (tmp_path / "experiments" / "registry.jsonl").read_text(encoding="utf-8").splitlines()]
    assert (line["status"], line["code"]) == ("refused", "GATE_BLOCKED")
    assert not (tmp_path / "preds").exists()
    assert export(twin, line["run_id"])[:1] == (7,)
    assert cli("gate", "--questions", tmp_path / "questions.yaml", "--answers", tmp_path / "answers.yaml", "--workdir", tmp_path)[0] == 7
    decided = cli("decide", "--mark", "proxy", "--rule", "framing-proxy@1", "--question", "q", "--option", "o", "--run", line["run_id"],
                  "--workdir", tmp_path)
    assert decided[0] == 0, decided
    assert cli("fetch", "--lock", twin["lock"], "--data-dir", twin["data"])[0] == 0


def test_a_missing_questions_file_closes_the_gate_of_run(tmp_path):
    twin = make_twin(tmp_path)
    (tmp_path / "questions.yaml").unlink()
    assert build(twin)[0] == 0
    code, printed = run(twin, "--reference")
    assert (code, printed["code"]) == (2, "QUESTIONS_MISSING")
