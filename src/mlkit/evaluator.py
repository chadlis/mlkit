"""The entry point of the evaluator job: the only place the held-out References are written (`docs/design.md`, "The wall").

`python -m mlkit.evaluator build` builds as `mlkit build` does, with `references-held_out.csv`. The job's workflow and
its reading budget are a later ticket's."""

import argparse
import sys
from pathlib import Path

from mlkit import build, decisions, frame
from mlkit.errors import KitError


def main(argv: list[str] | None = None) -> int:
    decisions.enter_process("evaluator")
    parser = argparse.ArgumentParser(prog="python -m mlkit.evaluator")
    commands = parser.add_subparsers(dest="command", required=True)
    held_out = commands.add_parser("build", help="build the panel with the held-out References")
    held_out.add_argument("--lock", type=Path, default=Path("data.lock.json"))
    held_out.add_argument("--data-dir", type=Path, default=Path("data"))
    held_out.add_argument("--frame", type=Path, default=Path("frame.yaml"))
    held_out.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        build.build(args.lock, args.data_dir, frame.load(args.frame), args.out, held_out=True)
    except KitError as error:
        print(f"{error.code}: {error.message}", file=sys.stderr)
        return error.exit
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
