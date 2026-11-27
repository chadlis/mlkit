"""`mlkit`: the command line. Every command prints, with `--json`, one object `{"ok", "code", "exit", "message", "details"}`."""

import argparse
import json
import sys
from pathlib import Path

from mlkit import build, data_report, decisions, export, fetch, frame, gate, markers, run, status
from mlkit.errors import EXIT_GATE, EXIT_HELD_OUT, EXIT_INVALID, EXIT_OK, KitError


def _fetch(args) -> dict:
    present = (args.data_dir / fetch.read_lock(args.lock)["local_path"]).exists()
    path = fetch.fetch(args.lock, args.data_dir)
    return {"message": f"{path} {'was in place and' if present else 'was downloaded and'} matches {args.lock}",
            "path": str(path), "downloaded": not present}


def _build(args) -> dict:
    if args.held_out:
        raise KitError("HELD_OUT_REFUSED", EXIT_HELD_OUT, "the held-out References are written by the evaluator entry point only",
                       {"entry_point": "python -m mlkit.evaluator build"})
    report = build.build(args.lock, args.data_dir, frame.load(args.frame), args.out)
    rates = ", ".join(f"{as_of} {rate:.3f}" for as_of, rate in report["positive_rate"].items())
    return {"message": f"{report['counts']['items']} Items in {args.out}; positive rate per dev date: {rates}",
            "out": str(args.out), "frame_digest": report["frame_digest"], "counts": report["counts"],
            "positive_rate": report["positive_rate"], "files": report["files"]}


def _run(args) -> dict:
    if args.reference == bool(args.pipeline):
        raise KitError("USAGE", EXIT_INVALID, "a run takes exactly one of --reference or --pipeline PATH, with --null as a modifier")
    line = run.launch(args.frame, args.build, args.workdir, args.pipeline, args.null, dev_diagnostics=args.dev_diagnostics)
    said = f"null run {'at chance' if line['null']['passed'] else 'outside chance'}" if args.null else "counted"
    details = {"run_id": line["run_id"], "metric": line["metric"], "message": f"{line['run_id']} {said}: {line['metric']['name']} {line['metric']['value']}"}
    if args.null:
        details["null"] = line["null"]
    if "excluded_untrainable_dates" in line:
        count = line["excluded_untrainable_dates"]
        details["excluded_untrainable_dates"] = count
        details["message"] += f". Excluded untrainable dates: {count}"
    if "dev_diagnostics" in line:
        details["dev_diagnostics"] = line["dev_diagnostics"]
        details["message"] += f". Development diagnostics: {line['dev_diagnostics']}"
    return details


def _export(args) -> dict:
    result = export.export(args.run, args.workdir, args.out, args.without_settings)
    return {"message": f"{result['items']} Items of {args.run} exported to {args.out}", **result}


def _data_report(args) -> dict:
    result = data_report.write(frame.load(args.frame), args.build, args.workdir)
    return {"message": f"The {result['as_of']} training fold report is at {result['path']}", **result}


def _decide(args) -> dict:
    source = {"run": args.run, "stop": args.stop, "pull_request": args.pull_request}
    stale = markers.read(args.workdir)[1] if args.mark.upper() in decisions.OWNER_MARKS else []
    for marker in stale:
        print(f"stale conductor marker, ignored: {marker} names a process that is gone", file=sys.stderr)
    line = decisions.append(args.workdir, question=args.question, option=args.option, mark=args.mark.upper(), source=source,
                            by=decisions.process(), rule=args.rule, words_file=args.words_file,
                            words=args.words, source_url=args.source, relayed_by=args.relayed_by)
    return {"message": f"{line['id']} {line['mark']} by {line['by']}: {line['option']}", "id": line["id"], "line": line,
            **({"stale_markers": [str(marker) for marker in stale]} if stale else {})}


def _cite(args) -> dict:
    citation = decisions.cite(args.workdir, args.id)
    return {"message": citation, "citation": citation}


def _gate(args) -> dict:
    found = gate.state(args.questions, args.answers, args.workdir)
    if found["blocking"]:
        raise KitError("GATE_BLOCKED", EXIT_GATE, f"phase {found['phase']}: {', '.join(found['blocking'])} without an owner answer", found)
    return {"message": f"no blocking question is left; open: {', '.join(found['open']) or 'nothing'}", **found}


def _status(args) -> dict:
    found = status.read(args.workdir, args.frame or args.workdir / "frame.yaml")
    return {"message": status.describe(found), **found}


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise KitError("USAGE", EXIT_INVALID, message)


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(prog="mlkit", description="Build the twin's panel, run the reference, and export its scores for Hypotrail.")
    commands = parser.add_subparsers(dest="command", metavar="COMMAND", parser_class=_Parser)

    def command(name, help, handler):
        sub = commands.add_parser(name, help=help)
        sub.add_argument("--json", action="store_true", help="print one JSON object")
        sub.set_defaults(handler=handler)
        return sub

    fetch = command("fetch", "download the twin once from its public source, checked against the lock", _fetch)
    fetch.add_argument("--lock", type=Path, default=Path("data.lock.json"), metavar="LOCK")
    fetch.add_argument("--data-dir", type=Path, default=Path("data"), metavar="DIR")

    build = command("build", "build the entity x date panel: items.csv, features.csv, references-dev.csv, build.json", _build)
    build.add_argument("--lock", type=Path, default=Path("data.lock.json"), metavar="LOCK")
    build.add_argument("--data-dir", type=Path, default=Path("data"), metavar="DIR")
    build.add_argument("--frame", type=Path, default=Path("frame.yaml"), metavar="FRAME")
    build.add_argument("--out", type=Path, default=Path("build"), metavar="DIR")
    build.add_argument("--held-out", action="store_true", help="refused here (exit 9): only the evaluator entry point writes the held-out References")

    run = command("run", "fit and score the reference rule or a pipeline on the dev windows, and count the run", _run)
    run.add_argument("--reference", action="store_true", help="the reference rule (recency)")
    run.add_argument("--pipeline", type=Path, metavar="PATH", help="a pipeline module: fit and score on the dev windows")
    run.add_argument("--null", action="store_true", help="with --reference or --pipeline: permuted target, must score at chance")
    run.add_argument("--dev-diagnostics", action="store_true", help="report development diagnostics for one counted classifier candidate")
    run.add_argument("--frame", type=Path, default=Path("frame.yaml"), metavar="FRAME")
    run.add_argument("--build", type=Path, default=Path("build"), metavar="DIR")
    run.add_argument("--workdir", type=Path, default=Path("."), metavar="DIR", help="where preds/ and experiments/registry.jsonl live")

    report = command("data-report", "write the declared training fold's HTML report to experiments/", _data_report)
    report.add_argument("--frame", type=Path, default=Path("frame.yaml"), metavar="FRAME")
    report.add_argument("--build", type=Path, default=Path("build"), metavar="DIR")
    report.add_argument("--workdir", type=Path, default=Path("."), metavar="DIR")

    export = command("export", "write scores.csv, mapping.json and population.json of a counted run", _export)
    export.add_argument("--run", required=True, metavar="RUN_ID")
    export.add_argument("--workdir", type=Path, default=Path("."), metavar="DIR")
    export.add_argument("--out", type=Path, default=Path("export"), metavar="DIR")
    export.add_argument(
        "--without-settings",
        action="store_true",
        help="leave `settings` out of mapping.json, for the Hypotrail commits that refuse it (MAPPING_KEY_UNKNOWN)",
    )

    decide = command("decide", "append one HUMAN, RELAYED or PROXY decision to decisions/log.jsonl", _decide)
    decide.add_argument("--question", required=True, metavar="TEXT", help="what is decided: a gate question, a stop, a candidate kept")
    decide.add_argument("--option", required=True, metavar="TEXT", help="the option kept")
    decide.add_argument("--mark", required=True, choices=["proxy", "human", "relayed"])
    decide.add_argument("--rule", metavar="NAME@VERSION", help="PROXY only, required: the rule applied")
    decide.add_argument("--words-file", type=Path, metavar="FILE", help="HUMAN only, required: a file the person wrote, read whole")
    decide.add_argument("--words", metavar="TEXT", help="RELAYED only, required: the owner's words, verbatim")
    decide.add_argument("--source", metavar="HTTPS_URL", help="RELAYED only, required: the message that contains the words")
    decide.add_argument("--relayed-by", metavar="NAME", help="RELAYED only, required: the agent that copied the words")
    decide.add_argument("--run", metavar="RUN_ID", help="cite a run of experiments/registry.jsonl")
    decide.add_argument("--stop", metavar="STOP_ID", help="cite a stop of stops/")
    decide.add_argument("--pull-request", metavar="URL@COMMIT", help="cite a merged pull request: https://github.com/<owner>/<repo>/pull/<n>@<40-hex merge commit>")
    decide.add_argument("--workdir", type=Path, default=Path("."), metavar="DIR", help="where decisions/, stops/ and experiments/ live")

    cite = command("cite", "print the kit-citation/1 line of a decision that exists at the kit commit", _cite)
    cite.add_argument("id", metavar="K-NNNN")
    cite.add_argument("--workdir", type=Path, default=Path("."), metavar="DIR", help="the kit checkout that holds decisions/log.jsonl")

    gate = command("gate", "the gate: the phase, its blocking owner questions, and the commands open", _gate)
    gate.add_argument("--questions", type=Path, default=Path("questions.yaml"), metavar="FILE")
    gate.add_argument("--answers", type=Path, default=Path("answers.yaml"), metavar="FILE")
    gate.add_argument("--workdir", type=Path, default=Path("."), metavar="DIR", help="where decisions/log.jsonl lives")

    summary = command("status", "read the budget, runs, open stops and decision evidence", _status)
    summary.add_argument("--frame", type=Path, metavar="FRAME", help="the frame, defaulting to frame.yaml in the work directory")
    summary.add_argument("--workdir", type=Path, default=Path("."), metavar="DIR", help="the kit work directory")
    return parser


def _print(result: dict, as_json: bool) -> None:
    if as_json:
        print(json.dumps(result, sort_keys=True))
    elif result["ok"]:
        print(result["message"])
    else:
        print(f"{result['code']}: {result['message']}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    as_json = "--json" in argv
    try:
        args = build_parser().parse_args(argv)
        if not getattr(args, "handler", None):
            raise KitError("USAGE", EXIT_INVALID, "a command is required: fetch, build, run, export, decide, cite, gate or status")
        details = args.handler(args)
        result = {"ok": True, "code": "OK", "exit": EXIT_OK, "message": details.pop("message", "done"), "details": details}
    except KitError as error:
        result = {"ok": False, "code": error.code, "exit": error.exit, "message": error.message, "details": error.details}
    _print(result, as_json)
    return result["exit"]


if __name__ == "__main__":
    raise SystemExit(main())
