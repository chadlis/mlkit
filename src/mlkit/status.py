"""Read the kit status and label the evidence of each answer."""

from collections import Counter
from pathlib import Path

from mlkit import decisions, frame, gate, run, stops


def read(workdir: Path, frame_path: Path) -> dict:
    selected = frame.load(frame_path)
    records = [record for record in run.registry_lines(workdir) if record.get("frame_digest") == selected.digest]
    spent = sum(record.get("candidates_compared", 0) for record in records if record["status"] == "counted")
    decision_lines = decisions.lines(workdir)
    gate_state = gate.state(workdir / "questions.yaml", workdir / "answers.yaml", workdir)
    if gate_state["phase"] is None:
        del gate_state["phase"]
    return {
        "schema_version": "kit-status/1",
        "kit_commit": run.kit_commit(),
        "frame_digest": selected.digest,
        "budget": {"exploration_comparisons": {"allowed": selected.exploration_comparisons, "spent": spent}},
        "runs": {"dev": dict(Counter(record["status"] for record in records))},
        "open_stops": [{key: stop[key] for key in ("id", "rule", "run")} for stop in stops.open_records(workdir)],
        "gate": gate_state,
        "decisions": [
            {**{key: line[key] for key in ("id", "mark", "question", "option")}, "level": decisions.level(line)}
            for line in decision_lines
        ],
    }


def describe(document: dict) -> str:
    budget = document["budget"]["exploration_comparisons"]
    state = document["gate"]
    opened = ", ".join(state["open"]) or "none"
    waiting = ", ".join(state["blocking"]) or "none"
    open_stops = ", ".join(stop["id"] for stop in document["open_stops"]) or "none"
    lines = [
        f"Exploration comparisons: {budget['spent']} of {budget['allowed']} spent",
        f"Dev runs: {sum(document['runs']['dev'].values())}",
        f"Open stops: {open_stops}",
        f"Open commands: {opened}",
        f"Blocking owner questions: {waiting}",
    ]
    for answer in state["answers"]:
        mark = answer.get("mark", "unavailable").lower()
        result = "counted" if answer["counted"] else answer["why"]
        lines.append(f"{answer['question']}: {mark} ({result})")
    for line in document["decisions"]:
        label = line["mark"].lower()
        if line["level"] == "human_unverified":
            label += " (human_unverified)"
        lines.append(f"{line['id']} {label}: {line['question']} -> {line['option']}")
    return "\n".join(lines)
