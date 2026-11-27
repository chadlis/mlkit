"""The conductor's marker files, `experiments/conductor/<conduct_id>.json` of the run directory (the `--workdir` of a command).

`held` is for the conductor's loop, which is not built yet: it writes the marker, the pid and start time of its process, when
the block starts, and removes it when the block ends, on an error, SIGINT or SIGTERM too. While a marker names a live process, `mlkit decide --mark
human` refuses, whatever `MLKIT_PROCESS` says. A marker whose process is gone is stale: it is reported and ignored. A marker
that cannot be read, or a marker directory that is a file or cannot be listed, refuses `HUMAN` rather than being ignored.

Like the process marker, this is a guard against an accidental `HUMAN` write, not a wall and not authentication. SIGKILL or a
power loss leaves the marker, stale. A process can delete the file. A child that resets `MLKIT_CONDUCTOR_DIR` and gives
another run directory, or a process the conductor did not start, sees no marker outside its own run directory. A reused pid
reads as live. A person's command in the same run directory while the loop runs is refused as well."""

import contextlib
import datetime as dt
import json
import os
import signal
from pathlib import Path

from mlkit.errors import EXIT_INVALID, KitError

CONDUCTOR_DIR = Path("experiments") / "conductor"
# Set by `held`, as an absolute path, for the conductor and its children, so that a child given another run directory finds the marker.
MARKER_VARIABLE = "MLKIT_CONDUCTOR_DIR"


def directory(workdir: Path) -> Path:
    return (workdir / CONDUCTOR_DIR).resolve()


def directories(workdir: Path) -> list[Path]:
    """Where markers are looked for: the run directory's, and the one an ancestor conductor named in the environment."""
    found = [directory(workdir)]
    named = os.environ.get(MARKER_VARIABLE)
    if named and Path(named).resolve() not in found:
        found.append(Path(named).resolve())
    return found


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _unreadable(path: Path, reason: str) -> KitError:
    return KitError("CONDUCTOR_MARKER_UNREADABLE", EXIT_INVALID, f"a conductor marker cannot be read, so HUMAN is refused: {path}: {reason}",
                    {"marker": str(path)})


def _listed(place: Path) -> list[Path]:
    """The marker files of one directory. A missing directory holds none; one that is a file or cannot be listed is refused,
    where a glob would read it as empty."""
    try:
        return [entry for entry in place.iterdir() if entry.name.endswith(".json")]
    except FileNotFoundError:
        return []
    except OSError as error:
        raise _unreadable(place, repr(error)) from None


def _pid(marker: Path) -> int:
    try:
        pid = json.loads(marker.read_text(encoding="utf-8"))["pid"]
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError) as error:
        raise _unreadable(marker, repr(error)) from None
    if type(pid) is not int or pid <= 0:
        raise _unreadable(marker, "the pid is not a positive integer")
    return pid


def read(workdir: Path) -> tuple[list[Path], list[Path]]:
    """The markers whose process is alive, and the stale ones. Reads only."""
    found = sorted(marker for place in directories(workdir) for marker in _listed(place))
    live = [marker for marker in found if _alive(_pid(marker))]
    return live, [marker for marker in found if marker not in live]


def _terminated(number: int, frame) -> None:
    raise SystemExit(128 + number)


@contextlib.contextmanager
def held(workdir: Path, conduct_id: str):
    """Holds the marker of `conduct_id` in `workdir` while the block runs, and yields its path."""
    os.environ[MARKER_VARIABLE] = str(directory(workdir))
    # SIGTERM raises, as SIGINT does, so that the `finally` below removes the marker. SIGKILL leaves it.
    previous = signal.signal(signal.SIGTERM, _terminated)
    marker = directory(workdir) / f"{conduct_id}.json"
    try:
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps({"pid": os.getpid(), "start_time": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")}) + "\n",
                          encoding="utf-8")
        yield marker
    finally:
        marker.unlink(missing_ok=True)
        signal.signal(signal.SIGTERM, previous)
