from datetime import datetime
import sqlite3
import pandas as pd


def init_portfolio_tables(conn: sqlite3.Connection) -> None:
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS tax_lots (
            lot_id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticker TEXT NOT NULL,
            buy_date TEXT NOT NULL,
            shares REAL NOT NULL,
            cost_basis_per_share REAL NOT NULL,
            is_open INTEGER NOT NULL DEFAULT 1
        );
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS realized_sales (
            sale_id INTEGER PRIMARY KEY AUTOINCREMENT,
            lot_id INTEGER NOT NULL,
            ticker TEXT NOT NULL,
            sell_date TEXT NOT NULL,
            shares_sold REAL NOT NULL,
            sell_price REAL NOT NULL,
            realized_gain REAL NOT NULL,
            holding_days INTEGER NOT NULL,
            is_long_term INTEGER NOT NULL,
            FOREIGN KEY (lot_id) REFERENCES tax_lots(lot_id)
        );
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS weekly_runs (
            eval_date TEXT PRIMARY KEY,
            weekly_budget REAL NOT NULL,
            ending_portfolio_value REAL NOT NULL,
            cash_balance REAL NOT NULL
        );
    """)
    conn.commit()


def has_run_date(conn: sqlite3.Connection, eval_date_str: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM weekly_runs WHERE eval_date = ?",
        (eval_date_str,),
    ).fetchone()
    return row is not None


def record_weekly_run(
    conn: sqlite3.Connection,
    eval_date_str: str,
    weekly_budget: float,
    ending_portfolio_value: float,
    cash_balance: float,
) -> None:
    conn.execute(
        """
        INSERT OR REPLACE INTO weekly_runs
            (eval_date, weekly_budget, ending_portfolio_value, cash_balance)
        VALUES (?, ?, ?, ?)
        """,
        (eval_date_str, float(weekly_budget), float(ending_portfolio_value), float(cash_balance)),
    )
    conn.commit()


def record_dca_buys(
    conn: sqlite3.Connection,
    dca_plan_df: pd.DataFrame,
    buy_date_str: str,
) -> None:
    if dca_plan_df.empty:
        return
    cur = conn.cursor()
    for _, r in dca_plan_df.iterrows():
        shares = float(r["est_shares"])
        price = float(r["close_adj"])
        if shares > 0 and price > 0:
            cur.execute(
                """
                INSERT INTO tax_lots (ticker, buy_date, shares, cost_basis_per_share, is_open)
                VALUES (?, ?, ?, ?, 1)
                """,
                (r["ticker"], buy_date_str, shares, price),
            )
    conn.commit()


def sell_lot_fifo(
    conn: sqlite3.Connection,
    lot_id: int,
    sell_date_str: str,
    sell_price: float,
    shares_to_sell: float | None = None,
    st_tax_rate: float = 0.24,
    lt_tax_rate: float = 0.15,
) -> float:
    cur = conn.cursor()
    row = cur.execute(
        """
        SELECT ticker, buy_date, shares, cost_basis_per_share
        FROM tax_lots
        WHERE lot_id = ? AND is_open = 1
        """,
        (lot_id,),
    ).fetchone()
    if row is None:
        return 0.0

    ticker, buy_date_str, open_shares, cost_per_share = row
    open_shares = float(open_shares)
    cost_per_share = float(cost_per_share)
    qty = open_shares if shares_to_sell is None else min(float(shares_to_sell), open_shares)
    if qty <= 0:
        return 0.0

    holding_days = (
        datetime.strptime(sell_date_str, "%Y-%m-%d").date()
        - datetime.strptime(buy_date_str, "%Y-%m-%d").date()
    ).days
    is_long_term = int(holding_days > 365)
    tax_rate = lt_tax_rate if is_long_term else st_tax_rate

    gross_proceeds = qty * float(sell_price)
    realized_gain = gross_proceeds - (qty * cost_per_share)
    tax_owed = max(0.0, realized_gain) * tax_rate
    net_proceeds = gross_proceeds - tax_owed

    remaining_shares = open_shares - qty
    if remaining_shares <= 1e-9:
        cur.execute(
            "UPDATE tax_lots SET shares = 0.0, is_open = 0 WHERE lot_id = ?",
            (lot_id,),
        )
    else:
        cur.execute(
            "UPDATE tax_lots SET shares = ? WHERE lot_id = ?",
            (remaining_shares, lot_id),
        )

    cur.execute(
        """
        INSERT INTO realized_sales (
            lot_id, ticker, sell_date, shares_sold, sell_price,
            realized_gain, holding_days, is_long_term
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            lot_id,
            ticker,
            sell_date_str,
            qty,
            float(sell_price),
            realized_gain,
            holding_days,
            is_long_term,
        ),
    )
    conn.commit()
    return net_proceeds