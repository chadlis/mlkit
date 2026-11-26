"""`mlkit`: the command line. Every command prints, with `--json`, one object `{"ok", "code", "exit", "message", "details"}`."""

import argparse
import json
import sys
from pathlib import Path

from mlkit import build, export, fetch, frame, run
from mlkit.errors import EXIT_HELD_OUT, EXIT_INVALID, EXIT_OK, KitError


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
    line = run.launch(args.frame, args.build, args.workdir, args.pipeline, args.null)
    said = f"null run {'at chance' if line['null']['passed'] else 'outside chance'}" if args.null else "counted"
    return {"message": f"{line['run_id']} {said}: {line['metric']['name']} {line['metric']['value']}",
            "run_id": line["run_id"], "metric": line["metric"], **({"null": line["null"]} if args.null else {})}


def _export(args) -> dict:
    result = export.export(args.run, args.workdir, args.out, args.without_settings)
    return {"message": f"{result['items']} Items of {args.run} exported to {args.out}", **result}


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
    run.add_argument("--frame", type=Path, default=Path("frame.yaml"), metavar="FRAME")
    run.add_argument("--build", type=Path, default=Path("build"), metavar="DIR")
    run.add_argument("--workdir", type=Path, default=Path("."), metavar="DIR", help="where preds/ and experiments/registry.jsonl live")

    export = command("export", "write scores.csv, mapping.json and population.json of a counted run", _export)
    export.add_argument("--run", required=True, metavar="RUN_ID")
    export.add_argument("--workdir", type=Path, default=Path("."), metavar="DIR")
    export.add_argument("--out", type=Path, default=Path("export"), metavar="DIR")
    export.add_argument(
        "--without-settings",
        action="store_true",
        help="leave `settings` out of mapping.json, for the Hypotrail commits that refuse it (MAPPING_KEY_UNKNOWN)",
    )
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
            raise KitError("USAGE", EXIT_INVALID, "a command is required: fetch, build, run or export")
        details = args.handler(args)
        result = {"ok": True, "code": "OK", "exit": EXIT_OK, "message": details.pop("message", "done"), "details": details}
    except KitError as error:
        result = {"ok": False, "code": error.code, "exit": error.exit, "message": error.message, "details": error.details}
    _print(result, as_json)
    return result["exit"]


if __name__ == "__main__":
    raise SystemExit(main())
