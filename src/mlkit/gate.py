"""The gate: `questions.yaml` lists the blocking questions of each phase and the commands the phase opens; `answers.yaml` points
each answer at a line of the decision log. An answer counts only when its line is `HUMAN`, answers that question's text, and
is not marked `example`."""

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
        why = ("example answer" if answer.get("example") else
               "no such line in the decision log" if line is None else
               f"marked {line['mark']}, not HUMAN" if line["mark"] != "HUMAN" else
               "the line answers another question" if line["question"] != texts.get(answer.get("question")) else None)
        read.append({"question": answer.get("question"), "decision": answer.get("decision"), "counted": why is None, **({"why": why} if why else {})})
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
        waiting = f"phase {found['phase']}: {', '.join(found['blocking'])} without a HUMAN answer" if found["phase"] else "no phase opens it"
        raise KitError("GATE_BLOCKED", EXIT_GATE, f"{command} waits for the gate ({waiting})", {"command": command, **found})
