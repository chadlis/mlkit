"""The gate: `questions.yaml` lists the blocking questions of each phase and the commands the phase opens; `answers.yaml` points
each answer at a line of the decision log. An answer counts when its line is `HUMAN` or a well-formed `RELAYED` line,
answers that question's text, and is outside the examples."""

from pathlib import Path

import yaml

from mlkit import decisions
from mlkit.errors import EXIT_GATE, EXIT_INVALID, KitError


def _yaml(path: Path, code: str) -> dict:
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise KitError(code, EXIT_INVALID, f"no {path}", {"file": str(path)}) from None
    except (OSError, yaml.YAMLError) as error:
        raise KitError("GATE_FILE_INVALID", EXIT_INVALID, f"{path} cannot be read ({error})", {"file": str(path)}) from None
    if not isinstance(document, dict):
        raise KitError("GATE_FILE_INVALID", EXIT_INVALID, f"{path} is not a mapping", {"file": str(path)})
    return document


def _refusal(answer: dict, line: dict | None, texts: dict) -> str | None:
    if answer.get("example"):
        return "example answer"
    if line is None:
        return "no such line in the decision log"
    mark = line.get("mark")
    if mark not in decisions.OWNER_MARKS:
        return f"marked {mark}, an owner answer is required"
    if mark == "RELAYED" and not decisions.valid_relayed_line(line):
        return "invalid relayed decision"
    if line["question"] != texts.get(answer.get("question")):
        return "the line answers another question"
    return None


def state(questions_path: Path, answers_path: Path, workdir: Path) -> dict:
    """The current phase (the first with a blocking question left, None when none is), its blocking questions, the commands the
    phases before it open, and how each answer was read."""
    phases = _yaml(questions_path, "QUESTIONS_MISSING").get("phases") or []
    given = (_yaml(answers_path, "ANSWERS_MISSING").get("answers") or []) if answers_path.exists() else []
    texts = {question["id"]: question["text"] for phase in phases for question in phase["questions"]}
    log = {line["id"]: line for line in decisions.lines(workdir)}
    read, answered = [], set()
    for answer in given:
        line = log.get(answer.get("decision"))
        why = _refusal(answer, line, texts)
        report = {"question": answer.get("question"), "decision": answer.get("decision"), "counted": why is None}
        if line is not None and line.get("mark") in (*decisions.OWNER_MARKS, "PROXY"):
            report["mark"] = line["mark"]
        if why:
            report["why"] = why
        read.append(report)
        if why is None:
            answered.add(answer["question"])
    opened = []
    for phase in phases:
        blocking = [question["id"] for question in phase["questions"] if question.get("blocking") and question["id"] not in answered]
        if blocking:
            return {"phase": phase["phase"], "blocking": blocking, "open": opened, "answers": read}
        opened += [command for command in phase.get("opens", []) if command not in opened]
    return {"phase": None, "blocking": [], "open": opened, "answers": read}


def require(workdir: Path, command: str) -> None:
    """Refuses `command` (exit 7) unless the gate of `workdir` (its `questions.yaml` and `answers.yaml`) has opened it."""
    found = state(workdir / "questions.yaml", workdir / "answers.yaml", workdir)
    if command not in found["open"]:
        waiting = f"phase {found['phase']}: {', '.join(found['blocking'])} without an owner answer" if found["phase"] else "no phase opens it"
        raise KitError("GATE_BLOCKED", EXIT_GATE, f"{command} waits for the gate ({waiting})", {"command": command, **found})
