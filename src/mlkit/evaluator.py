"""The evaluator entry point and its one-reading reservation and acceptance rule."""

import argparse
import json
import os
import sys
import tempfile
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path

from mlkit import build, decisions, evaluator_context, frame, gate
from mlkit.errors import EXIT_BUDGET, EXIT_DATA, EXIT_INVALID, KitError


def _reading_spent() -> KitError:
    return KitError("EVALUATION_READING_SPENT", EXIT_BUDGET, "the project reading has already been reserved")


def _reserve(ledger: Path, digest: str) -> None:
    """Persist one reservation in the project ledger before entering the private phase."""
    try:
        directory = os.open(ledger, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fd = os.open("reading.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=directory)
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(json.dumps({"frame_digest": digest}) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.fsync(directory)
        finally:
            os.close(directory)
    except FileExistsError:
        raise _reading_spent() from None
    except OSError:
        raise KitError("EVALUATION_LEDGER_UNAVAILABLE", EXIT_DATA, "the project reservation could not be saved") from None


def _verify_frame(source: Path, digest: str) -> None:
    try:
        matches = frame.load(source).digest == digest
    except Exception:
        # Any failure to decode, parse or canonicalize a replay prevents verification after reservation.
        matches = False
    if not matches:
        raise KitError("EVALUATION_FRAME_CHANGED", EXIT_INVALID,
                       "the frame digest changed after the project reading was reserved")


def _number(value) -> Decimal:
    if type(value) not in (int, float):
        raise ValueError
    number = Decimal(str(value))
    if not number.is_finite() or not -1 <= number <= 1:
        raise ValueError
    return number


def _verdict(frozen: frame.Frame, rule: frame.AcceptanceRule, report: dict) -> dict:
    try:
        if type(report) is not dict:
            raise ValueError
        snapshot = report.copy()
        if any(type(key) is not str for key in snapshot):
            raise ValueError
        control, method = snapshot["control_run"], snapshot["interval_method"]
        if (type(control) is not str or type(method) is not str or control != rule.control_run or method != rule.method
                or _number(snapshot["interval_level"]) != rule.level):
            raise ValueError
        delta, bounds = snapshot["delta"], snapshot["interval"]
        change = _number(delta) if delta is not None else None
        usable, omitted = snapshot["usable_resamples"], snapshot["omitted_dates"]
        if type(usable) is not int or type(omitted) is not int or usable < 0 or omitted < 0:
            raise ValueError
        lower = None
        if bounds is not None:
            if type(bounds) not in (list, tuple) or usable == 0:
                raise ValueError
            # Validate and publish the same detached numeric interval.
            bounds = tuple(bounds)
            if len(bounds) != 2:
                raise ValueError
            lower, upper = map(_number, bounds)
            if lower > upper:
                raise ValueError
    except (KeyError, TypeError, ValueError):
        raise KitError("EVALUATION_AGGREGATE_INVALID", EXIT_DATA,
                       "the aggregate report must match the framed Control, interval method and level") from None
    accepted = lower is not None and change is not None and lower > rule.lower_bound_gt and change >= rule.delta_ge
    return {
        "control_run": rule.control_run, "frame_digest": frozen.digest, "verdict": "accepted" if accepted else rule.on_reject,
        "delta": delta, "interval": bounds, "usable_resamples": usable, "omitted_dates": omitted,
    }


def adjudicate(workdir: Path, source: Path, ledger: Path, publication: Path,
               calculate: Callable[[frame.Frame, frame.AcceptanceRule], dict]) -> Path:
    """Reserve the one project reading, then apply its frozen rule to the job's aggregate report.

    The job owns the fixed persistent ledger directory and its private calculation. A local output directory is never the ledger.
    """
    gate.require(workdir, "evaluate")
    frozen = frame.load(source)
    rule = frame.acceptance(frozen)
    _reserve(ledger, frozen.digest)
    _verify_frame(source, frozen.digest)
    try:
        report = calculate(frozen, rule)
    except Exception:
        raise KitError("EVALUATION_CALCULATION_FAILED", EXIT_DATA,
                       "the evaluator could not produce an aggregate report") from None
    result = _verdict(frozen, rule, report)
    _verify_frame(source, frozen.digest)
    path = publication / "verdict.json"
    try:
        # Keep interrupted writes outside the publication directory.
        with tempfile.TemporaryDirectory(prefix=".verdict-", dir=publication.parent) as scratch:
            staged = Path(scratch) / path.name
            staged.write_text(json.dumps(result, allow_nan=False, sort_keys=True) + "\n", encoding="utf-8")
            publication.mkdir(mode=0o700)
            staged.replace(path)
    except (OSError, ValueError):
        raise KitError("EVALUATION_PUBLICATION_FAILED", EXIT_DATA, "the aggregate verdict could not be saved") from None
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m mlkit.evaluator")
    commands = parser.add_subparsers(dest="command", required=True)
    held_out = commands.add_parser("build", help="build the panel with the held-out References")
    verify = commands.add_parser("verify", help="check the frozen evaluation inputs without reading the panel or reserving a reading")
    read = commands.add_parser("read", help="read the protected Partition and publish its aggregate report")
    for command in (held_out, verify, read):
        command.add_argument("--lock", type=Path, default=Path("data.lock.json"))
        command.add_argument("--data-dir", type=Path, default=Path("data"))
        command.add_argument("--frame", type=Path, default=Path("frame.yaml"))
        command.add_argument("--out", type=Path, required=True)
        command.add_argument("--ledger", type=Path, required=command is not held_out)
    for command in (verify, read):
        command.add_argument("--workdir", type=Path, required=True)
        command.add_argument("--hypotrail-checkout", type=Path, required=True)
        command.add_argument("--candidate", required=True)
    args = parser.parse_args(argv)
    try:
        decisions.enter_process("evaluator")
        evaluator_context.require()
        if args.command == "build":
            if args.ledger is None:
                raise KitError("EVALUATION_LEDGER_UNAVAILABLE", EXIT_DATA, "the evaluator build requires a project ledger")
            evaluator_context.require_outside_checkout(args.data_dir, args.out, args.ledger)
            frozen = frame.load(args.frame)
            _reserve(args.ledger, frozen.digest)
            _verify_frame(args.frame, frozen.digest)
            try:
                build.build(args.lock, args.data_dir, frozen, args.out, held_out=True)
            except Exception:
                raise KitError("EVALUATION_CALCULATION_FAILED", EXIT_DATA, "the evaluator could not build the protected panel") from None
        else:
            from mlkit import evaluator_job

            # A replay with the same output path must return the spent refusal even if that path now exists.
            if args.command == "read" and os.path.lexists(args.ledger / "reading.json"):
                raise _reading_spent()
            inputs = evaluator_job.preflight(args)
            if args.command == "read":
                _reserve(args.ledger, inputs.frame.digest)
                _verify_frame(args.frame, inputs.frame.digest)
                evaluator_job.read(args, inputs, _verdict, _verify_frame)
    except KitError as error:
        print(f"{error.code}: {error.message}", file=sys.stderr)
        return error.exit
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
