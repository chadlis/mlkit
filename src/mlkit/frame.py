"""The frozen frame (`frame.yaml`): the twin's task, its windows, its metric and its budget, and the digest that keys every run.

The digest is the sha256 of the frame's values as canonical JSON (sorted keys, no spaces, dates as ISO text), so a
comment or a reordering does not change it and any value does.
"""

import datetime as dt
import hashlib
import json
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import yaml

from mlkit.errors import EXIT_INVALID, KitError


@dataclass(frozen=True)
class Frame:
    values: dict
    digest: str
    as_of: tuple[dt.date, ...]
    horizon: dt.timedelta
    label_cutoff: dt.date
    dev: tuple[dt.date, ...]
    held_out: tuple[dt.date, ...]
    fraction: float
    exploration_comparisons: int
    too_good: float
    stagnation_runs: int
    stagnation_gain: float
    budget_reached: bool
    training_only: tuple[dt.date, ...] = ()
    training_report_date: dt.date | None = None
    exclude_untrainable_dates: bool = False

    def mature(self, as_of: dt.date) -> bool:
        return as_of + self.horizon <= self.label_cutoff

    def partition(self, as_of: dt.date) -> str:
        """`dev`, `held_out`, or empty: an immature date, or one in no window."""
        if not self.mature(as_of):
            return ""
        return "dev" if as_of in self.dev else "held_out" if as_of in self.held_out else ""


@dataclass(frozen=True)
class AcceptanceRule:
    control_run: str
    method: str
    level: Decimal
    lower_bound_gt: Decimal
    delta_ge: Decimal
    on_reject: str


def acceptance(frame: Frame) -> AcceptanceRule:
    """Read the acceptance rule only when the evaluator needs it. Legacy development frames still load."""
    try:
        rule = frame.values["acceptance"]
        interval = rule["interval"]
        require = rule["require"]
        budget = frame.values["budget"]["held_out_readings"]
        if (set(rule) != {"control_run", "interval", "require", "on_reject"}
                or set(interval) != {"method", "level"} or set(require) != {"lower_bound_gt", "delta_ge"}
                or rule["control_run"] != "r-0001" or rule["on_reject"] != "keep_control"
                or interval["method"] != "m2_paired_entity_bootstrap" or type(budget) is not int or budget != 1):
            raise ValueError
        values = interval["level"], require["lower_bound_gt"], require["delta_ge"]
        if any(type(value) not in (int, float) for value in values):
            raise ValueError
        level, lower_bound_gt, delta_ge = (Decimal(str(value)) for value in values)
        if not (all(value.is_finite() for value in (level, lower_bound_gt, delta_ge)) and 0 < level < 1
                and -1 <= lower_bound_gt <= 1 and -1 <= delta_ge <= 1):
            raise ValueError
    except (KeyError, TypeError, ValueError):
        raise KitError("EVALUATION_RULE_INVALID", EXIT_INVALID,
                       "the frame needs a supported ranking acceptance rule and one project reading") from None
    return AcceptanceRule(rule["control_run"], interval["method"], level, lower_bound_gt, delta_ge, rule["on_reject"])


def _plain(value):
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_plain(item) for item in value]
    if isinstance(value, dt.date):
        return value.isoformat()
    return value


def digest_of(values: dict) -> str:
    return hashlib.sha256(json.dumps(_plain(values), sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _months(first: dt.date, last: dt.date) -> tuple[dt.date, ...]:
    dates, current = [], first
    while current <= last:
        dates.append(current)
        current = dt.date(current.year + current.month // 12, current.month % 12 + 1, 1)
    return tuple(dates)


def _invalid(path: Path, why: str) -> KitError:
    return KitError("FRAME_INVALID", EXIT_INVALID, f"{path}: {why}", {"frame": str(path)})


def load(path: Path, *, content: bytes | None = None) -> Frame:
    try:
        values = yaml.safe_load(path.read_text(encoding="utf-8") if content is None else content.decode("utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise _invalid(path, f"not readable as YAML ({error})") from None
    try:
        dates = lambda part: (dt.date.fromisoformat(str(part["first"])), dt.date.fromisoformat(str(part["last"])))
        first, last = dates(values["as_of"])
        if values["as_of"]["step"] != "month" or first.day != 1:
            raise ValueError("as_of steps by month from a first day of a month")
        as_of = _months(first, last)
        windows = {name: [d for d in as_of if dates(values["windows"][name])[0] <= d <= dates(values["windows"][name])[1]]
                   for name in ("dev", "held_out")}
        training_only, report_date = (), None
        if "training" in values:
            training = values["training"]
            if not isinstance(training["only_dates"], list) or training["exclude_untrainable_dates"] is not True:
                raise ValueError("training declares an early date list and shared exclusion of untrainable dates")
            training_only = tuple(dt.date.fromisoformat(str(day)) for day in training["only_dates"])
            report_date = dt.date.fromisoformat(str(training["report_date"]))
            if not training_only or tuple(sorted(set(training_only))) != training_only or any(day.day != 1 or day >= first for day in training_only):
                raise ValueError("training-only dates must be unique first days of months before the evaluation calendar, in order")
            if not windows["dev"] or report_date != windows["dev"][-1]:
                raise ValueError("the training report date must be the last dev date")
        frame = Frame(values=_plain(values), digest=digest_of(values), as_of=as_of,
                      horizon=dt.timedelta(days=int(values["horizon_days"])),
                      label_cutoff=dt.date.fromisoformat(str(values["label_cutoff"])),
                      dev=tuple(windows["dev"]), held_out=tuple(windows["held_out"]),
                      fraction=float(values["metric"]["fraction"]),
                      exploration_comparisons=int(values["budget"]["exploration_comparisons"]),
                      too_good=float(values["stops"]["too_good"]["recall_over_ceiling"]),
                      stagnation_runs=int(values["stops"]["stagnation"]["runs"]),
                      stagnation_gain=float(values["stops"]["stagnation"]["min_gain"]),
                      budget_reached=bool(values["stops"]["budget_reached"]), training_only=training_only,
                      training_report_date=report_date, exclude_untrainable_dates="training" in values)
    except (KeyError, TypeError, ValueError) as error:
        raise _invalid(path, f"lacks a usable value ({error})") from None
    if not frame.dev or not frame.held_out:
        raise _invalid(path, "a window holds no as-of date")
    if not all(frame.mature(d) for d in frame.dev + frame.held_out):
        raise _invalid(path, "a window holds an immature date")
    if frame.training_only and not all(day + frame.horizon <= frame.dev[0] for day in frame.training_only):
        raise _invalid(path, "every training-only date must mature by the first dev date")
    if frame.dev[-1] + frame.horizon > frame.held_out[0]:
        raise _invalid(path, "a dev label window closes after the first held-out date")
    return frame
