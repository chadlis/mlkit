"""A synthetic Online Retail II: an .xlsx with the twin's columns and sheets, its lock and a small frame. Offline."""

import contextlib
import datetime as dt
import hashlib
import io
import json
import os
import subprocess
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import escape

from mlkit.cli import main

HEADER = ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID", "Country"]
EPOCH = dt.datetime(1899, 12, 30)
MEMBER = "online_retail_II.xlsx"


@dataclass(frozen=True)
class Line:
    invoice: str
    customer: str | None
    at: dt.datetime
    quantity: int = 1
    price: float = 1.0
    stock: str = "85123A"

    def cells(self):
        serial = (self.at - EPOCH).total_seconds() / 86400
        number = lambda text: float(text) if text.isdigit() else text  # the real file stores numeric ids as numbers
        return [number(self.invoice), number(self.stock), "ITEM", self.quantity, serial, self.price,
                None if self.customer is None else float(self.customer), "United Kingdom"]


def _column(index: int) -> str:
    return "ABCDEFGH"[index]


def write_xlsx(path: Path, sheets: list[tuple[str, list[Line]]]) -> None:
    """Shared strings for text and numbers for the rest, as the real file has them."""
    strings: list[str] = []

    def cell(ref, value):
        if value is None:
            return ""
        if isinstance(value, str):
            if value not in strings:
                strings.append(value)
            return f'<c r="{ref}" t="s"><v>{strings.index(value)}</v></c>'
        return f'<c r="{ref}"><v>{value!r}</v></c>'

    sheet_xml = []
    for _, lines in sheets:
        rows = [HEADER] + [line.cells() for line in lines]
        body = "".join(
            f'<row r="{r}">' + "".join(cell(f"{_column(c)}{r}", v) for c, v in enumerate(row)) + "</row>"
            for r, row in enumerate(rows, start=1)
        )
        sheet_xml.append(f'<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>{body}</sheetData></worksheet>')
    main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    workbook = (f'<workbook xmlns="{main}" xmlns:r="{rel}"><sheets>'
                + "".join(f'<sheet name="{escape(name)}" sheetId="{i}" r:id="rId{i}"/>' for i, (name, _) in enumerate(sheets, start=1))
                + "</sheets></workbook>")
    rels = ('<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            + "".join(f'<Relationship Id="rId{i}" Type="{rel}/worksheet" Target="worksheets/sheet{i}.xml"/>' for i in range(1, len(sheets) + 1))
            + f'<Relationship Id="rIdS" Type="{rel}/sharedStrings" Target="sharedStrings.xml"/></Relationships>')
    shared = f'<sst xmlns="{main}">' + "".join(f"<si><t>{escape(s)}</t></si>" for s in strings) + "</sst>"
    with zipfile.ZipFile(path, "w") as archive:
        for name, text in [("xl/workbook.xml", workbook), ("xl/_rels/workbook.xml.rels", rels), ("xl/sharedStrings.xml", shared)]:
            archive.writestr(zipfile.ZipInfo(name, (2020, 1, 1, 0, 0, 0)), text)
        for i, text in enumerate(sheet_xml, start=1):
            archive.writestr(zipfile.ZipInfo(f"xl/worksheets/sheet{i}.xml", (2020, 1, 1, 0, 0, 0)), text)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


FRAME = """\
status: proposal
entity: customer_id
as_of: {first: 2011-01-01, last: 2011-06-01, step: month}
horizon_days: 30
label: any_purchase_in_horizon
label_cutoff: 2011-05-16
windows:
  dev: {first: 2011-01-01, last: 2011-02-01}
  held_out: {first: 2011-04-01, last: 2011-04-01}
metric: {name: recall_at_top_fraction, fraction: 0.5, per: as_of, aggregate: mean}
budget: {held_out_readings: 1, exploration_comparisons: 4, compute: {wall_seconds: 60, runs_per_cycle: 3}}
stops: {too_good: {recall_over_ceiling: 0.95}, stagnation: {runs: 3, min_gain: 0.005}, budget_reached: true}
"""

# The synthetic twin's own gate: one phase without a question, which opens what the committed gate guards. It holds no answer.
OPEN_GATE = """\
phases:
  - {phase: twin, opens: [run, export, evaluate], questions: []}
"""

EVALUATOR_JOB = {
    "GITHUB_ACTIONS": "true",
    "GITHUB_EVENT_NAME": "workflow_dispatch",
    "GITHUB_REF": "refs/heads/main",
    "GITHUB_REPOSITORY": "chadlis/mlkit",
    "GITHUB_WORKFLOW_REF": "chadlis/mlkit/.github/workflows/evaluator.yml@refs/heads/main",
    "GITHUB_JOB": "held-out-reading",
    "GITHUB_SERVER_URL": "https://github.com",
    "GITHUB_RUN_ID": "1234567890",
    "GITHUB_ACTOR": "chadlis",
}


def evaluator_cli(*args, job: bool = True, env: dict | None = None) -> subprocess.CompletedProcess:
    variables = {key: value for key, value in os.environ.items() if key not in EVALUATOR_JOB and key != "MLKIT_PROCESS"}
    variables.update(EVALUATOR_JOB if job else {})
    variables.update(env or {})
    return subprocess.run([sys.executable, "-m", "mlkit.evaluator", *map(str, args)], capture_output=True, text=True, env=variables)


def evaluator_build(twin, out: Path, *, job: bool = True) -> subprocess.CompletedProcess:
    ledger = twin["root"] / "protected-build-ledger"
    ledger.mkdir(exist_ok=True)
    return evaluator_cli("build", "--lock", twin["lock"], "--data-dir", twin["data"], "--frame", twin["frame"],
                         "--out", out, "--ledger", ledger, job=job)


def T(text: str) -> dt.datetime:
    return dt.datetime.fromisoformat(text)


def planted_lines() -> tuple[list[Line], list[Line]]:
    """Two sheets with planted cases. The as-of dates are 2011-01-01 to 2011-06-01, the horizon 30 days, the last observed day 2011-05-15."""
    first = [
        Line("500001", "10001", T("2010-12-15 10:00"), 2, 3.0),  # A: eligible at 2011-01-01
        Line("500002", "10001", T("2011-01-01 00:00"), 5, 100.0),  # A: at the as-of date: in the label, in no feature of 2011-01-01
        Line("500003", "10002", T("2010-12-20 09:00")),  # B
        Line("500005", "10003", T("2010-12-20 09:00")),  # C
        Line("500007", "10004", T("2010-12-01 12:00")),  # D
        Line("500010", None, T("2010-12-10 12:00")),  # no customer: dropped
        Line("500012", "10006", T("2011-01-05 08:00"), 1, 7.0),  # F: the first sheet ends on the day the second starts
    ]
    second = [
        Line("500012", "10006", T("2011-01-05 08:00"), 1, 7.0),  # F again: the second sheet repeats that day
        Line("C500008", "10004", T("2011-01-10 12:00"), -1),  # D: a cancellation is no purchase
        Line("500009", "10004", T("2011-01-12 12:00"), -3),  # D: a line of quantity <= 0 is no purchase
        Line("500011", "10005", T("2011-01-15 12:00")),  # E: eligible from 2011-02-01 only
        Line("500006", "10003", T("2011-01-30 23:59:59")),  # C: the last second of the label window of 2011-01-01
        Line("500004", "10002", T("2011-01-31 00:00")),  # B: at as_of + horizon exactly: outside the label of 2011-01-01
        Line("500013", "10007", T("2011-03-20 08:00")),  # G
        Line("500014", "10007", T("2011-04-10 08:00")),  # G: in the label of the held-out date 2011-04-01
        Line("500015", "10008", T("2011-05-15 18:00")),  # the last observed day
    ]
    return first, second


def make_twin(root: Path, sheets: list[tuple[str, list[Line]]] | None = None, frame: str = FRAME, *, synthetic_threshold: bool = True) -> dict:
    """Write the synthetic workspace, including a test-only screen policy when requested."""
    if sheets is None:
        first, second = planted_lines()
        sheets = [("Year 2010", first), ("Year 2011", second)]
    data = root / "data"
    data.mkdir(parents=True, exist_ok=True)
    write_xlsx(data / MEMBER, sheets)
    lock = {
        "schema_version": "data-sources/1",
        "sources": [{
            "dataset_id": "synthetic-online-retail-ii",
            "download_url": "https://example.invalid/online+retail+ii.zip",
            "archive_sha256": "0" * 64,
            "member": MEMBER,
            "local_path": MEMBER,
            "sha256": sha256(data / MEMBER),
            "size_bytes": (data / MEMBER).stat().st_size,
            "license": "CC-BY-4.0",
        }],
    }
    (root / "data.lock.json").write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    if synthetic_threshold:
        frame += "\nleakage: {ratio_to_ceiling: 1.0}\n"
    (root / "frame.yaml").write_text(frame, encoding="utf-8")
    registry = Path(__file__).resolve().parents[1] / "features.yaml"
    (root / "features.yaml").write_bytes(registry.read_bytes())
    (root / "questions.yaml").write_text(OPEN_GATE, encoding="utf-8")
    return {"root": root, "data": data, "lock": root / "data.lock.json", "frame": root / "frame.yaml",
            "build": root / "build", "export": root / "export"}


def cli(*args) -> tuple[int, dict]:
    """Runs `mlkit ARGS --json` in process; returns its exit and its printed object."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = main([str(a) for a in args] + ["--json"])
    return code, json.loads(out.getvalue())


def build(twin, *extra):
    return cli("build", "--lock", twin["lock"], "--data-dir", twin["data"], "--frame", twin["frame"], "--out", twin["build"], *extra)


def run_reference(twin):
    return cli("run", "--reference", "--frame", twin["frame"], "--build", twin["build"], "--workdir", twin["root"])


def run(twin, *args):
    """`mlkit run ARGS` on the twin's frame, build and workdir."""
    return cli("run", *args, "--frame", twin["frame"], "--build", twin["build"], "--workdir", twin["root"])


def wide_lines(customers: int = 200) -> list[Line]:
    """One sheet of `customers` customers who all bought on 2010-12-10: the even ones buy again in the label window of
    2011-01-01, every third one in that of 2011-02-01. Wide enough for the null run's band to tell a leak from chance."""
    lines = []
    for i in range(customers):
        customer = str(20000 + i)
        lines.append(Line(f"6{i:05d}", customer, T("2010-12-10 10:00")))
        if i % 2 == 0:
            lines.append(Line(f"7{i:05d}", customer, T("2011-01-10 10:00")))
        if i % 3 == 0:
            lines.append(Line(f"8{i:05d}", customer, T("2011-02-10 10:00")))
    lines.append(Line("900000", "29999", T("2011-05-15 18:00")))  # the last observed day
    return lines


def export(twin, run_id, *extra):
    return cli("export", "--run", run_id, "--workdir", twin["root"], "--out", twin["export"], *extra)
