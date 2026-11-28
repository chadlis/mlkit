"""The builder: the twin's lines, cleaned by declared rules, into the entity x date panel of the frame.

One Item per (customer, as-of date) for each customer with a purchase before the date. Its features use only the
purchases before the as-of date; its label, only those in `[as_of, as_of + horizon)`. Outside the evaluator entry point
no held-out label is computed, so none can be written or reported.
"""

import bisect
import csv
import datetime as dt
import hashlib
import json
import os
import stat
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

from mlkit import evaluator_context, fetch, xlsx
from mlkit.errors import EXIT_DATA, KitError
from mlkit.frame import Frame

EPOCH = dt.datetime(1899, 12, 30)
COLUMNS = ("Invoice", "Quantity", "InvoiceDate", "Price", "Customer ID")

RULES = [
    {"name": "drop-sheet-overlap",
     "rule": "a line of a sheet dated on or after the first day of the next sheet is dropped: the twin's next sheet repeats those lines"},
    {"name": "drop-no-customer", "rule": "a line without a Customer ID is dropped: it has no entity"},
    {"name": "purchase-is-non-cancelled-positive-quantity",
     "rule": "a purchase is a line whose Invoice does not start with C and whose Quantity is above 0, of any StockCode; other lines are in no feature and no label"},
]

ITEM_COLUMNS = ["item_id", "entity_id", "as_of", "partition", "mature"]
FEATURE_COLUMNS = ["item_id", "recency_days", "frequency", "monetary"]
REFERENCE_COLUMNS = ["item_id", "label"]
TRAINING_FILE = "training.csv"
TRAINING_COLUMNS = [*ITEM_COLUMNS[:3], *FEATURE_COLUMNS[1:], "label"]


@dataclass
class Purchases:
    times: list[dt.datetime]
    invoices: list[str]
    amounts: list[float]


def _contract(message: str, details: dict | None = None) -> KitError:
    return KitError("DATA_CONTRACT", EXIT_DATA, message, details)


def _invalid_build_artifact(path: Path) -> KitError:
    code = "TRAINING_ARTIFACT_INVALID" if path.name == TRAINING_FILE else "BUILD_ARTIFACT_INVALID"
    return KitError(code, EXIT_DATA, "the build artifact must be a regular file with one filesystem link", {"file": str(path)})


def _plain_build_file(entry: os.stat_result) -> bool:
    return stat.S_ISREG(entry.st_mode) and entry.st_nlink == 1


def _build_file_status(path: Path, *, dir_fd: int | None = None) -> os.stat_result | None:
    try:
        entry = path.lstat() if dir_fd is None else os.stat(path, dir_fd=dir_fd, follow_symlinks=False)
    except FileNotFoundError:
        return None
    if not _plain_build_file(entry):
        raise _invalid_build_artifact(path)
    return entry


def read_build_artifact(path: Path, *, dir_fd: int | None = None) -> bytes | None:
    """Read one unaliased regular build file through its checked descriptor."""
    entry = _build_file_status(path, dir_fd=dir_fd)
    if entry is None:
        return None
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        descriptor = os.open(path, flags) if dir_fd is None else os.open(path, flags, dir_fd=dir_fd)
    except OSError:
        raise _invalid_build_artifact(path) from None
    with os.fdopen(descriptor, "rb") as handle:
        actual = os.fstat(handle.fileno())
        if not _plain_build_file(actual) or not os.path.samestat(entry, actual):
            raise _invalid_build_artifact(path)
        return handle.read()


def _time(serial: str) -> dt.datetime:
    return EPOCH + dt.timedelta(seconds=round(float(serial) * 86400))


def _customer(value: str | None) -> str | None:
    if value is None or value.strip() == "":
        return None
    number = float(value)
    return str(int(number)) if number.is_integer() else value.strip()


def read_twin(path: Path) -> tuple[dict[str, Purchases], dict, dt.date]:
    """The purchases per customer, the lines each rule dropped, and the last observed day."""
    by_customer: dict[str, list[tuple[dt.datetime, str, float]]] = defaultdict(list)
    counts = {"lines": 0, **{rule["name"]: 0 for rule in RULES}}
    next_first_day, last_day = None, None
    for name, rows in xlsx.read_sheets(path, last_first=True):
        first_day = None
        for row in rows:
            if any(key not in row for key in COLUMNS):
                raise _contract(f"the sheet {name!r} lacks a column of {COLUMNS}", {"sheet": name})
            if row["InvoiceDate"] is None:
                continue
            counts["lines"] += 1
            at = _time(row["InvoiceDate"])
            first_day = at.date() if first_day is None else min(first_day, at.date())
            if next_first_day is not None and at.date() >= next_first_day:
                counts["drop-sheet-overlap"] += 1
                continue
            last_day = at.date() if last_day is None else max(last_day, at.date())
            customer = _customer(row["Customer ID"])
            if customer is None:
                counts["drop-no-customer"] += 1
                continue
            invoice, quantity = str(row["Invoice"] or ""), float(row["Quantity"] or 0)
            if invoice.startswith("C") or quantity <= 0:
                counts["purchase-is-non-cancelled-positive-quantity"] += 1
                continue
            by_customer[customer].append((at, invoice, quantity * float(row["Price"] or 0)))
        if first_day is not None:
            next_first_day = first_day if next_first_day is None else min(next_first_day, first_day)
    if last_day is None:
        raise _contract("the twin holds no dated line")
    purchases = {}
    for customer, lines in by_customer.items():
        lines.sort()
        purchases[customer] = Purchases([t for t, _, _ in lines], [i for _, i, _ in lines], [a for _, _, a in lines])
    return purchases, counts, last_day


def _prior_purchase_counts(purchases: dict[str, Purchases], as_of_dates: tuple[dt.date, ...]) -> dict[tuple[dt.date, str], int]:
    """Match each prediction to the end of its customer's strictly earlier purchase history."""
    import pandas as pd

    customers = sorted(purchases)
    history = pd.DataFrame(
        ((at, customer, count) for customer in customers for count, at in enumerate(purchases[customer].times, start=1)),
        columns=["purchased_at", "customer", "purchase_count"],
    )
    if history.empty or not as_of_dates:
        return {}

    # A stable sort preserves the purchase positions when times within a customer tie.
    history = history.sort_values("purchased_at", kind="stable")
    cutoffs = [dt.datetime.combine(as_of, dt.time()) for as_of in sorted(as_of_dates)]
    predictions = pd.DataFrame(
        ((cutoff, customer) for cutoff in cutoffs for customer in customers),
        columns=["cutoff", "customer"],
    )
    matched = pd.merge_asof(
        predictions, history, left_on="cutoff", right_on="purchased_at", by="customer",
        direction="backward", allow_exact_matches=False,
    ).dropna(subset=["purchase_count"])
    return {(row.cutoff.date(), row.customer): int(row.purchase_count) for row in matched.itertuples(index=False)}


def panel(purchases: dict[str, Purchases], frame: Frame, held_out: bool) -> tuple[list, list, dict[str, list]]:
    """Items, features, and the References per Partition; held-out References only with `held_out`."""
    items, features, references = [], [], {"dev": [], "held_out": []}
    before_counts = _prior_purchase_counts(purchases, frame.as_of)
    customers = sorted(purchases)
    for as_of in frame.as_of:
        start = dt.datetime.combine(as_of, dt.time())
        end = start + frame.horizon
        partition, mature = frame.partition(as_of), frame.mature(as_of)
        labelled = partition == "dev" or (partition == "held_out" and held_out)
        for customer in customers:
            before = before_counts.get((as_of, customer), 0)
            if before == 0:
                continue
            bought = purchases[customer]
            item_id = f"{customer}@{as_of.isoformat()}"
            items.append([item_id, customer, as_of.isoformat(), partition, "true" if mature else "false"])
            features.append([item_id, (as_of - bought.times[before - 1].date()).days, len(set(bought.invoices[:before])),
                             f"{sum(bought.amounts[:before]):.2f}"])
            if labelled:
                label = 1 if bisect.bisect_left(bought.times, end) > before else 0
                references[partition].append([item_id, label])
    return items, features, references


def _write_csv(path: Path, header: list[str], rows: list) -> dict:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
    content = path.read_bytes()
    return {"sha256": hashlib.sha256(content).hexdigest(), "size_bytes": len(content)}


def _write_training(out: Path, purchases: dict[str, Purchases], frame: Frame) -> dict:
    """Apply the same panel construction to the training-only dates and keep the result in a kit-only file."""
    training_frame = replace(frame, as_of=frame.training_only, dev=frame.training_only)
    items, features, references = panel(purchases, training_frame, held_out=False)
    rows = [
        [*item[:3], *feature[1:], label]
        for item, feature, (_, label) in zip(items, features, references["dev"], strict=True)
    ]
    with TemporaryDirectory(dir=out) as directory:
        staged = Path(directory) / TRAINING_FILE
        entry = _write_csv(staged, TRAINING_COLUMNS, rows)
        staged.replace(out / TRAINING_FILE)
    return entry


def _source(lock_path, data_dir, frame, out):
    if frame.training_only:
        _build_file_status(out / TRAINING_FILE)
    source = fetch.read_lock(lock_path)
    path = fetch.fetch(lock_path, data_dir)
    purchases, counts, last_day = read_twin(path)
    if last_day + dt.timedelta(days=1) != frame.label_cutoff:
        raise KitError("LABEL_CUTOFF_MISMATCH", EXIT_DATA,
                       f"the frame's label_cutoff {frame.label_cutoff} is not the day after the last observed day {last_day}",
                       {"label_cutoff": frame.label_cutoff.isoformat(), "last_observed_day": last_day.isoformat()})
    return source, purchases, counts, last_day


def _write_manifest(out: Path, report: dict) -> None:
    (out / "build.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_build(out, frame, source, purchases, counts, last_day, *, held_out):
    items, feature_rows, references = panel(purchases, frame, held_out)
    out.mkdir(parents=True, exist_ok=True)
    files = {"items.csv": _write_csv(out / "items.csv", ITEM_COLUMNS, items)}
    files["references-dev.csv"] = _write_csv(out / "references-dev.csv", REFERENCE_COLUMNS, references["dev"])
    if held_out:
        files["references-held_out.csv"] = _write_csv(out / "references-held_out.csv", REFERENCE_COLUMNS, references["held_out"])
    kit_files = {"features.csv": _write_csv(out / "features.csv", FEATURE_COLUMNS, feature_rows)}
    if frame.training_only:
        kit_files[TRAINING_FILE] = _write_training(out, purchases, frame)
    by_date = defaultdict(list)
    for item_id, label in references["dev"]:
        by_date[item_id.split("@")[1]].append(label)
    rates = {as_of: sum(labels) / len(labels) for as_of, labels in sorted(by_date.items())}
    report = {
        "schema_version": "ranking-build/1",
        "source": {"dataset_id": source.get("dataset_id"), "member": source["member"], "sha256": source["sha256"]},
        "frame_digest": frame.digest,
        "label_cutoff": frame.label_cutoff.isoformat(),
        "last_observed_day": last_day.isoformat(),
        "rules": RULES,
        "dropped": {rule["name"]: counts[rule["name"]] for rule in RULES},
        "counts": {"lines": counts["lines"], "customers": len(purchases), "items": len(items),
                   "items_mature": sum(row[4] == "true" for row in items)},
        "positive_rate": rates,
        "files": files,
        "kit_files": kit_files,
    }
    _write_manifest(out, report)
    return report


def build(lock_path: Path, data_dir: Path, frame: Frame, out: Path, held_out: bool = False) -> dict:
    """Writes `items.csv`, `features.csv`, `references-dev.csv` (and `references-held_out.csv` with `held_out`) and `build.json`."""
    if held_out:
        evaluator_context.require()
    return _write_build(out, frame, *_source(lock_path, data_dir, frame, out), held_out=held_out)


def build_evaluator[Launch](lock_path: Path, data_dir: Path, frame: Frame, out: Path, launch: Callable[[], Launch]) -> tuple[dict, Launch]:
    """Keep protected References uncomputed until the launcher has screened and scored without them."""
    evaluator_context.require()
    source = _source(lock_path, data_dir, frame, out)
    report = _write_build(out, frame, *source, held_out=False)
    launched = launch()
    _, purchases, _, _ = source
    _, _, references = panel(purchases, replace(frame, as_of=frame.held_out), held_out=True)
    filename = "references-held_out.csv"
    report["files"][filename] = _write_csv(out / filename, REFERENCE_COLUMNS, references["held_out"])
    _write_manifest(out, report)
    return report, launched
