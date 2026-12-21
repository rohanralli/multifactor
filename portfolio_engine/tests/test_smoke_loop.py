import sqlite3
import pandas as pd

from portfolio_engine.db import init_portfolio_tables, sell_lot_fifo
from portfolio_engine.dca import run_weekly_step


def _make_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    init_portfolio_tables(conn)
    return conn


def test_weekly_step_idempotency_prevents_double_buy():
    conn = _make_conn()
    panel = pd.DataFrame([
        {"date": "2026-01-09", "ticker": "AAA", "close_adj": 100.0, "daily_vol": 0.02, "composite_alpha_z": 1.2, "stretch_z": 0.1},
    ])
    res1 = run_weekly_step(conn, panel, "2026-01-09", weekly_budget=500.0, max_pos_weight=1.0)
    res2 = run_weekly_step(conn, panel, "2026-01-09", weekly_budget=500.0, max_pos_weight=1.0)

    lots = pd.read_sql_query("SELECT * FROM tax_lots", conn)
    assert res1["skipped_duplicate"] is False
    assert res2["skipped_duplicate"] is True
    assert len(lots) == 1


def test_partial_fifo_sale_and_long_term_flag():
    conn = _make_conn()
    conn.execute(
        "INSERT INTO tax_lots (ticker, buy_date, shares, cost_basis_per_share, is_open) VALUES (?, ?, ?, ?, 1)",
        ("AAA", "2024-01-01", 10.0, 50.0),
    )
    conn.commit()

    net_proceeds = sell_lot_fifo(conn, lot_id=1, sell_date_str="2026-01-15", sell_price=100.0, shares_to_sell=4.0)
    lot = pd.read_sql_query("SELECT shares, is_open FROM tax_lots WHERE lot_id = 1", conn).iloc[0]
    sale = pd.read_sql_query("SELECT * FROM realized_sales", conn).iloc[0]

    assert lot["shares"] == 6.0
    assert lot["is_open"] == 1
    assert sale["is_long_term"] == 1
    assert sale["realized_gain"] == 200.0
    assert net_proceeds == 400.0 - (200.0 * 0.15)