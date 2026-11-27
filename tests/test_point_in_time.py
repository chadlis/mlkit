"""Point-in-time feature checks on a synthetic purchase history."""

import ast
import csv
import sqlite3
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from mlkit.build import panel, read_twin
from mlkit.frame import load
from twin import MEMBER, Line, T, build, make_twin, write_xlsx


@pytest.fixture
def history():
    return [
        Line("500001", "10001", T("2010-12-15 10:00"), 2, 3.25),
        Line("500001", "10001", T("2010-12-15 10:00"), 1, 1.75),
        Line("500002", "10002", T("2010-12-31 23:59:59"), 3, 5.0),
        Line("500003", "10001", T("2011-01-01 00:00"), 1, 100.0),
        Line("500004", "10003", T("2011-01-01 00:00"), 1, 10.0),
        Line("C500005", "10004", T("2010-12-20 00:00"), 2, 10.0),
        Line("500006", "10004", T("2010-12-20 00:00"), 0, 10.0),
        Line("500007", "10004", T("2010-12-20 00:00"), -1, 10.0),
        Line("500008", "10004", T("2011-01-15 12:00"), 1, 4.0),
        Line("500009", "10002", T("2011-02-01 00:00"), 1, 200.0),
        Line("500010", None, T("2011-05-15 18:00")),
    ]


def test_builder_uses_a_strict_backward_join_per_customer(monkeypatch, tmp_path, history):
    joined = []
    merge_asof = pd.merge_asof

    def track_join(*args, **kwargs):
        joined.append(kwargs)
        return merge_asof(*args, **kwargs)

    monkeypatch.setattr(pd, "merge_asof", track_join)
    twin = make_twin(tmp_path, [("Purchases", history)])
    assert build(twin)[0] == 0
    assert joined
    assert all(join.get("by") == "customer" for join in joined)
    assert all(join.get("direction") == "backward" and join.get("allow_exact_matches") is False for join in joined)


def test_truncating_purchases_at_the_prediction_time_preserves_every_feature(tmp_path, history):
    twin = make_twin(tmp_path, [("Purchases", history)])
    prediction_time = T("2011-01-01 00:00")
    frame = replace(load(twin["frame"]), as_of=(prediction_time.date(),))
    before_prediction = [line for line in history if line.at < prediction_time]
    truncated = tmp_path / "truncated.xlsx"
    write_xlsx(truncated, [("Purchases", before_prediction)])

    complete_purchases, _, _ = read_twin(twin["data"] / MEMBER)
    truncated_purchases, _, _ = read_twin(truncated)
    full_items, full_features, _ = panel(complete_purchases, frame, held_out=False)
    truncated_items, truncated_features, _ = panel(truncated_purchases, frame, held_out=False)
    assert full_items == truncated_items
    assert full_features == truncated_features == [
        ["10001@2011-01-01", 17, 1, "8.25"],
        ["10002@2011-01-01", 1, 1, "15.00"],
    ]


def test_features_match_an_independent_sqlite_inequality_join(tmp_path, history):
    twin = make_twin(tmp_path, [("Purchases", history)])
    assert build(twin)[0] == 0
    frame = load(twin["frame"])
    prediction_dates = {as_of.isoformat() for as_of in frame.dev}
    with closing(sqlite3.connect(":memory:")) as database:
        database.execute("CREATE TABLE lines (customer TEXT, invoice TEXT, purchased_at TEXT, quantity INTEGER, price REAL)")
        database.executemany("INSERT INTO lines VALUES (?, ?, ?, ?, ?)", [
            (line.customer, line.invoice, line.at.isoformat(sep=" "), line.quantity, line.price) for line in history
        ])
        database.execute("CREATE TABLE predictions (at TEXT)")
        database.executemany("INSERT INTO predictions VALUES (?)", [(f"{as_of} 00:00:00",) for as_of in sorted(prediction_dates)])
        expected = database.execute("""
            SELECT customer || '@' || date(at),
                   CAST(julianday(date(at)) - julianday(date(MAX(purchased_at))) AS INTEGER),
                   COUNT(DISTINCT invoice), printf('%.2f', SUM(quantity * price))
            FROM predictions
            JOIN lines ON purchased_at < at
            WHERE customer IS NOT NULL AND substr(invoice, 1, 1) <> 'C' AND quantity > 0
            GROUP BY at, customer
            ORDER BY at, customer
        """).fetchall()
    with (twin["build"] / "features.csv").open(encoding="utf-8", newline="") as stream:
        observed = [(row["item_id"], int(row["recency_days"]), int(row["frequency"]), row["monetary"])
                    for row in csv.DictReader(stream) if row["item_id"].rsplit("@", 1)[1] in prediction_dates]
    assert observed == expected


def test_sqlite_stays_test_only_and_merge_asof_stays_in_the_builder():
    source = Path(__file__).resolve().parents[1] / "src" / "mlkit"
    for path in source.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                assert all(alias.name.partition(".")[0] != "sqlite3" for alias in node.names), path.name
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                assert node.module.partition(".")[0] != "sqlite3", path.name
                if node.module == "pandas" and any(alias.name == "merge_asof" for alias in node.names):
                    assert path == source / "build.py", path.name
            elif isinstance(node, ast.Attribute) and node.attr == "merge_asof":
                assert path == source / "build.py", path.name
