"""The decision log, `decisions/log.jsonl` in the form `kit-decision/1`, and its citation `kit-citation/1` (`contracts/kit-decision-1/`).

The writing process is named by `MLKIT_PROCESS`: unset or `cli` for the `mlkit` command, `conductor` or `evaluator` once
`enter_process` has marked a process. The marker is inherited by every child process, and `enter_process` refuses to
change it. A child process can reset the variable, and a shell that was never marked counts as `cli`. While a conductor
marker file names a live process (`mlkit.markers`), both kinds of recorded owner words are refused whatever the variable
says. A line's level is derived from its mark and source when it is cited, never stored."""

import datetime as dt
import json
import os
import re
import subprocess
from pathlib import Path
from urllib.parse import urlsplit

from mlkit import markers
from mlkit.errors import EXIT_INVALID, KitError

LOG = Path("decisions") / "log.jsonl"
STOPS = Path("stops")
REGISTRY = Path("experiments") / "registry.jsonl"
KIT = "chadlis/mlkit"
SCHEMA_VERSION = "kit-decision/1"
PROCESS_VARIABLE = "MLKIT_PROCESS"
PROCESSES = ("cli", "conductor", "evaluator")
RULE = re.compile(r"[a-z0-9_-]+@[0-9]+")
PULL_REQUEST = re.compile(r"https://github\.com/[^/]+/[^/]+/pull/[0-9]+@[0-9a-f]{40}")
ID = re.compile(r"K-[0-9]{4,}")
HUMAN_FIELDS = {"schema_version", "id", "time", "question", "option", "mark", "source", "by", "words"}
OWNER_MARKS = ("HUMAN", "RELAYED")
RELAY_RULE = "owner-relayed@1"
RELAYED_FIELDS = HUMAN_FIELDS | {"relayed_by", "rule"}


def _refused(code: str, message: str, details: dict | None = None) -> KitError:
    return KitError(code, EXIT_INVALID, message, details)


def process() -> str:
    """The process that writes: `cli` unless a marker says otherwise. An unknown marker is refused rather than read as `cli`.
    The variable is only what the environment says: a process that resets it, or was never marked, reads as `cli`."""
    role = os.environ.get(PROCESS_VARIABLE) or "cli"
    if role not in PROCESSES:
        raise _refused("PROCESS_UNKNOWN", f"{PROCESS_VARIABLE}={role} names no writer of the log: {', '.join(PROCESSES)}")
    return role


def enter_process(role: str) -> None:
    """Marks this process and its children as `role`. This call refuses to move a process marked `conductor` or `evaluator`
    to another role; it cannot stop the process or a child from resetting the variable."""
    current = process()
    if current != "cli" and current != role:
        raise _refused("PROCESS_MARKED", f"this process is the {current}'s and cannot become the {role}'s")
    os.environ[PROCESS_VARIABLE] = role


def lines(workdir: Path) -> list[dict]:
    path = workdir / LOG
    if not path.exists():
        return []
    return [json.loads(text) for text in path.read_text(encoding="utf-8").splitlines() if text.strip()]


def _https_source(value) -> bool:
    if not isinstance(value, str) or not value.startswith("https://") or "\\" in value:
        return False
    if any(character.isspace() or ord(character) < 32 or ord(character) == 127 for character in value):
        return False
    try:
        url = urlsplit(value)
        port = url.port
    except ValueError:
        return False
    return bool(url.hostname and url.username is None and url.password is None and (port is None or port > 0))


def valid_relayed_line(line) -> bool:
    """Check the offline shape required before a relay can count at the gate."""
    if not isinstance(line, dict) or set(line) != RELAYED_FIELDS:
        return False
    if (line["schema_version"], line["mark"], line["by"], line["rule"]) != (SCHEMA_VERSION, "RELAYED", "cli", RELAY_RULE):
        return False
    if not all(isinstance(line[name], str) and line[name].strip()
               for name in ("id", "question", "option", "time", "words", "relayed_by")):
        return False
    if not ID.fullmatch(line["id"]) or not _https_source(line["source"]):
        return False
    try:
        return dt.datetime.fromisoformat(line["time"]).utcoffset() is not None
    except ValueError:
        return False


def valid_human_line(line) -> bool:
    """Check the C4 shape of a HUMAN line as recorded by the CLI."""
    if not isinstance(line, dict) or set(line) != HUMAN_FIELDS:
        return False
    if (line["schema_version"], line["mark"], line["by"]) != (SCHEMA_VERSION, "HUMAN", "cli"):
        return False
    if not all(isinstance(line[name], str) and line[name].strip() for name in ("id", "question", "option", "words", "time")):
        return False
    if not ID.fullmatch(line["id"]):
        return False
    source = line["source"]
    if not isinstance(source, dict) or not source or source.keys() - {"run", "stop", "pull_request"}:
        return False
    if not all(isinstance(value, str) and value.strip() for value in source.values()):
        return False
    if "pull_request" in source and not PULL_REQUEST.fullmatch(source["pull_request"]):
        return False
    try:
        return dt.datetime.fromisoformat(line["time"]).utcoffset() is not None
    except ValueError:
        return False


def level(line: dict) -> str:
    """`pr` for a `HUMAN` line whose `source.pull_request` has the form of ADR 0006 in chadlis/hypotrail, `relayed` for any other
    `HUMAN` line or a `RELAYED` line, `none` for a `PROXY` line. `pr` means cited and form-checked offline: the pull
    request may not exist, or may not be merged at that commit."""
    if line["mark"] == "RELAYED":
        return "relayed"
    if line["mark"] != "HUMAN":
        return "none"
    cited = line["source"].get("pull_request")
    return "pr" if isinstance(cited, str) and PULL_REQUEST.fullmatch(cited) else "relayed"


def _source(workdir: Path, source: dict) -> dict:
    source = {key: value for key, value in source.items() if value is not None}
    if not source:
        raise _refused("SOURCE_MISSING", "a decision cites a run, a stop or a pull request: give --run, --stop or --pull-request")
    if "run" in source:
        path = workdir / REGISTRY
        runs = [json.loads(text)["run_id"] for text in path.read_text(encoding="utf-8").splitlines() if text.strip()] if path.exists() else []
        if source["run"] not in runs:
            raise _refused("RUN_UNKNOWN", f"{source['run']} is not in {path}", {"run": source["run"]})
    if "stop" in source and not (workdir / STOPS / f"{source['stop']}.json").is_file():
        raise _refused("STOP_UNKNOWN", f"no stop file {STOPS / source['stop']}.json in {workdir}", {"stop": source["stop"]})
    if "pull_request" in source and not PULL_REQUEST.fullmatch(source["pull_request"]):
        raise _refused("PULL_REQUEST_FORM", "a pull request is cited as https://github.com/<owner>/<repo>/pull/<n>@<40-hex merge commit>",
                       {"pull_request": source["pull_request"]})
    return source


def _words(words_file: Path | None) -> str:
    if words_file is None:
        raise _refused("HUMAN_WITHOUT_WORDS", "a HUMAN decision needs --words-file: the person's own words, in a file the person wrote")
    try:
        words = words_file.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise _refused("WORDS_UNREADABLE", f"{words_file} cannot be read as UTF-8 text ({error})", {"words_file": str(words_file)}) from None
    if not words.strip():
        raise _refused("HUMAN_WITHOUT_WORDS", f"{words_file} holds no words", {"words_file": str(words_file)})
    return words


def append(workdir: Path, *, question: str, option: str, mark: str, source: dict, by: str,
           rule: str | None = None, words_file: Path | None = None, words: str | None = None,
           source_url: str | None = None, relayed_by: str | None = None) -> dict:
    """Append a decision. Both owner marks require a CLI writer and no live conductor marker."""
    if not question.strip() or not option.strip():
        raise _refused("DECISION_EMPTY", "a decision names its question and the option kept")
    if mark != "RELAYED" and any(value is not None for value in (words, source_url, relayed_by)):
        raise _refused("RELAY_OPTIONS_REFUSED", "--words, --source and --relayed-by belong to RELAYED decisions")
    if mark == "PROXY":
        if rule is None:
            raise _refused("PROXY_WITHOUT_RULE", "a PROXY decision names its rule: --rule NAME@VERSION")
        if words_file is not None:
            raise _refused("PROXY_WITH_WORDS", "a PROXY decision holds a rule, not a person's words")
        if not RULE.fullmatch(rule):
            raise _refused("RULE_FORM", f"{rule} is not NAME@VERSION (lower case, digits, - and _)", {"rule": rule})
    elif mark in OWNER_MARKS:
        current = process()
        if by != "cli" or current != "cli":
            raise _refused(f"{mark}_REFUSED", f"the {by if by != 'cli' else current}'s process cannot write {mark}",
                           {"by": by, "process": current})
        running, _ = markers.read(workdir)
        if running:
            raise _refused("CONDUCTOR_RUNNING", f"a conductor's loop is running ({', '.join(map(str, running))}): {mark} is refused while it runs",
                           {"markers": [str(marker) for marker in running]})
        if mark == "HUMAN" and rule is not None:
            raise _refused("HUMAN_WITH_RULE", "a HUMAN decision holds the person's words, not a rule")
    else:
        raise _refused("MARK_UNKNOWN", f"{mark} is outside the decision marks HUMAN, RELAYED and PROXY")
    if by not in PROCESSES:
        raise _refused("PROCESS_UNKNOWN", f"{by} names no writer of the log: {', '.join(PROCESSES)}")
    if mark == "RELAYED":
        if rule is not None or words_file is not None or any(value is not None for value in source.values()):
            raise _refused("RELAYED_WITH_LEGACY_OPTIONS", "a relayed decision uses --words, --source and --relayed-by with a fixed rule")
        if not isinstance(words, str) or not words.strip():
            raise _refused("RELAYED_WITHOUT_WORDS", "a relayed decision needs the owner's verbatim words")
        if not isinstance(source_url, str) or not source_url.strip():
            raise _refused("RELAYED_WITHOUT_SOURCE", "a relayed decision needs the URL of the owner's message")
        if not _https_source(source_url):
            raise _refused("RELAYED_SOURCE_FORM", "a relayed decision needs an absolute HTTPS source URL without credentials")
        if not isinstance(relayed_by, str) or not relayed_by.strip():
            raise _refused("RELAYED_WITHOUT_RELAY", "a relayed decision names the agent that copied the words")
        evidence = {"words": words, "source": source_url, "relayed_by": relayed_by, "rule": RELAY_RULE}
    else:
        declared_source = _source(workdir, source)
        evidence = {"words": _words(words_file)} if mark == "HUMAN" else {"rule": rule}
        evidence["source"] = declared_source
    written = lines(workdir)
    number = max((int(line["id"][2:]) for line in written), default=0) + 1
    line = {"schema_version": SCHEMA_VERSION, "id": f"K-{number:04d}", "time": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "question": question, "option": option, "mark": mark, **evidence, "by": by}
    path = workdir / LOG
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(line, ensure_ascii=False) + "\n")
    return line


def _git(workdir: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=workdir, capture_output=True, text=True)


def cite(workdir: Path, decision_id: str) -> str:
    """The `kit-citation/1` line of a decision, at the commit checked out in `workdir`, which must hold that line as it is now."""
    if not ID.fullmatch(decision_id):
        raise _refused("DECISION_ID_FORM", f"{decision_id} is not K-NNNN", {"id": decision_id})
    found = [line for line in lines(workdir) if line["id"] == decision_id]
    if not found:
        raise _refused("DECISION_UNKNOWN", f"{decision_id} is not in {workdir / LOG}", {"id": decision_id})
    [line] = found
    head = _git(workdir, "rev-parse", "HEAD")
    commit = head.stdout.strip()
    if head.returncode != 0 or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise _refused("KIT_COMMIT_UNKNOWN", f"{workdir} has no commit checked out: a citation names the kit commit", {"workdir": str(workdir)})
    shown = _git(workdir, "show", f"{commit}:{LOG.as_posix()}")
    at_commit = [json.loads(text) for text in shown.stdout.splitlines() if text.strip()] if shown.returncode == 0 else []
    if line not in at_commit:
        raise _refused("CITED_LINE_NOT_COMMITTED", f"{decision_id} is not at commit {commit} as it is in the log: commit the log, then cite",
                       {"id": decision_id, "kit_commit": commit})
    return f"kit:{KIT}@{commit}:{LOG.as_posix()}#{decision_id};mark={line['mark']};level={level(line)}"
