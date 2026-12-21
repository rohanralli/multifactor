from datetime import date, datetime
import sqlite3
import numpy as np
import pandas as pd

from portfolio_engine.db import (
    has_run_date,
    record_dca_buys,
    record_weekly_run,
    sell_lot_fifo,
)


def _estimate_expected_further_drop(
    daily_vol: float,
    composite_alpha_z: float,
    horizon_days: int = 10,
    max_drop_cap: float = 0.50,
) -> float:
    if pd.isna(daily_vol) or daily_vol <= 0 or horizon_days <= 0:
        return 0.0
    if pd.isna(composite_alpha_z):
        alpha_multiplier = 1.15
    elif composite_alpha_z < 0:
        alpha_multiplier = 1.0 + min(abs(composite_alpha_z) * 0.25, 0.50)
    else:
        alpha_multiplier = 0.85
    return float(np.clip(daily_vol * np.sqrt(horizon_days) * alpha_multiplier, 0.0, max_drop_cap))


def get_tuned_weekly_dca_plan(
    latest_panel_df: pd.DataFrame,
    weekly_budget: float,
    current_holdings_value: dict[str, float] | None = None,
    total_portfolio_value: float | None = None,
    top_k: int = 3,
    min_alpha_z: float = 0.0,
    max_pos_weight: float = 0.10,
    max_stretch_z: float | None = 2.0,
    weighting: str = "alpha_tilt",
) -> pd.DataFrame:
    if weekly_budget <= 0:
        raise ValueError("weekly_budget must be positive.")

    holdings = current_holdings_value or {}
    df = latest_panel_df.dropna(subset=["close_adj", "composite_alpha_z"]).copy()
    df = df[df["composite_alpha_z"] >= min_alpha_z].copy()

    if max_stretch_z is not None and "stretch_z" in df.columns:
        df = df[df["stretch_z"] <= max_stretch_z]

    if total_portfolio_value and total_portfolio_value > 0 and max_pos_weight < 1.0:
        max_dollars = max_pos_weight * total_portfolio_value
        eligible = [t for t in df["ticker"] if holdings.get(t, 0.0) < max_dollars]
        df = df[df["ticker"].isin(eligible)]

    df = df.sort_values("composite_alpha_z", ascending=False)
    candidates = df.head(top_k).copy()

    cols = ["ticker", "close_adj", "composite_alpha_z", "weight", "alloc_dollars", "est_shares"]
    if candidates.empty:
        return pd.DataFrame(columns=cols)

    if weighting == "equal":
        candidates["weight"] = 1.0 / len(candidates)
    elif weighting == "alpha_tilt":
        shifted = (candidates["composite_alpha_z"] - min_alpha_z) + 0.1
        candidates["weight"] = shifted / shifted.sum()
    else:
        raise ValueError("weighting must be 'equal' or 'alpha_tilt'.")

    candidates["alloc_dollars"] = candidates["weight"] * weekly_budget
    candidates["est_shares"] = candidates["alloc_dollars"] / candidates["close_adj"]
    return candidates[cols].reset_index(drop=True)


def review_open_tax_lots(
    conn: sqlite3.Connection,
    latest_panel_df: pd.DataFrame,
    as_of_date_str: str | None = None,
    horizon_days: int = 10,
    alpha_exit_threshold: float = -0.5,
    st_tax_rate: float = 0.24,
    lt_tax_rate: float = 0.15,
) -> pd.DataFrame:
    as_of = (
        datetime.strptime(as_of_date_str, "%Y-%m-%d").date()
        if as_of_date_str
        else date.today()
    )
    lots_df = pd.read_sql_query(
        """
        SELECT lot_id, ticker, buy_date, shares, cost_basis_per_share
        FROM tax_lots
        WHERE is_open = 1 AND shares > 0
        """,
        conn,
    )
    output_cols = [
        "lot_id", "ticker", "buy_date", "holding_days", "is_long_term",
        "shares", "cost_basis_per_share", "close_adj", "position_value",
        "unrealized_gain", "composite_alpha_z", "tax_drag_pct",
        "expected_further_drop", "net_advantage_if_sell", "review_flag",
    ]
    if lots_df.empty:
        return pd.DataFrame(columns=output_cols)

    panel_cols = ["ticker", "close_adj", "composite_alpha_z"]
    if "daily_vol" in latest_panel_df.columns:
        panel_cols.append("daily_vol")

    merged = lots_df.merge(
        latest_panel_df[panel_cols].drop_duplicates(subset=["ticker"]),
        on="ticker",
        how="left",
    )

    rows = []
    for _, r in merged.iterrows():
        price = r.get("close_adj")
        holding_days = (as_of - datetime.strptime(r["buy_date"], "%Y-%m-%d").date()).days
        if pd.isna(price) or price <= 0:
            rows.append({
                "lot_id": int(r["lot_id"]),
                "ticker": r["ticker"],
                "buy_date": r["buy_date"],
                "holding_days": holding_days,
                "is_long_term": holding_days > 365,
                "shares": float(r["shares"]),
                "cost_basis_per_share": float(r["cost_basis_per_share"]),
                "close_adj": np.nan,
                "position_value": np.nan,
                "unrealized_gain": np.nan,
                "composite_alpha_z": np.nan,
                "tax_drag_pct": np.nan,
                "expected_further_drop": np.nan,
                "net_advantage_if_sell": np.nan,
                "review_flag": "MISSING_PRICE",
            })
            continue

        is_long_term = holding_days > 365
        tax_rate = lt_tax_rate if is_long_term else st_tax_rate
        shares = float(r["shares"])
        cost_per_share = float(r["cost_basis_per_share"])
        position_value = float(price) * shares
        unrealized_gain = position_value - (cost_per_share * shares)

        tax_bill = max(0.0, unrealized_gain) * tax_rate
        tax_drag_pct = tax_bill / position_value if position_value > 0 else 0.0

        alpha_z = r.get("composite_alpha_z", np.nan)
        exp_drop = _estimate_expected_further_drop(
            daily_vol=r.get("daily_vol", np.nan),
            composite_alpha_z=alpha_z,
            horizon_days=horizon_days,
        )
        net_adv = exp_drop - tax_drag_pct

        alpha_weak = pd.isna(alpha_z) or (alpha_z < alpha_exit_threshold)
        if unrealized_gain < 0 and alpha_weak:
            flag = "HARVEST_LOSS_CAREFULLY"
        elif alpha_weak and net_adv > 0:
            flag = "REVIEW_TRIM_OR_EXIT"
        else:
            flag = "HOLD"

        rows.append({
            "lot_id": int(r["lot_id"]),
            "ticker": r["ticker"],
            "buy_date": r["buy_date"],
            "holding_days": holding_days,
            "is_long_term": is_long_term,
            "shares": round(shares, 6),
            "cost_basis_per_share": round(cost_per_share, 4),
            "close_adj": round(float(price), 4),
            "position_value": round(position_value, 2),
            "unrealized_gain": round(unrealized_gain, 2),
            "composite_alpha_z": round(float(alpha_z), 3) if pd.notna(alpha_z) else np.nan,
            "tax_drag_pct": round(tax_drag_pct, 4),
            "expected_further_drop": round(exp_drop, 4),
            "net_advantage_if_sell": round(net_adv, 4),
            "review_flag": flag,
        })

    return pd.DataFrame(rows)[output_cols]


def compute_portfolio_state(
    conn: sqlite3.Connection,
    latest_panel_df: pd.DataFrame,
    cash_balance: float = 0.0,
) -> tuple[dict[str, float], float]:
    lots_df = pd.read_sql_query(
        """
        SELECT ticker, SUM(shares) AS shares
        FROM tax_lots
        WHERE is_open = 1 AND shares > 0
        GROUP BY ticker
        """,
        conn,
    )
    if lots_df.empty:
        return {}, float(cash_balance)

    prices = (
        latest_panel_df[["ticker", "close_adj"]]
        .dropna(subset=["close_adj"])
        .drop_duplicates(subset=["ticker"])
        .set_index("ticker")["close_adj"]
        .to_dict()
    )
    holdings_val: dict[str, float] = {}
    for _, row in lots_df.iterrows():
        px = prices.get(row["ticker"])
        if px is not None and px > 0:
            holdings_val[row["ticker"]] = float(row["shares"]) * float(px)

    return holdings_val, float(cash_balance) + sum(holdings_val.values())


def run_weekly_step(
    conn: sqlite3.Connection,
    panel_df: pd.DataFrame,
    eval_date_str: str,
    weekly_budget: float,
    cash_balance: float = 0.0,
    auto_execute_exits: bool = False,
    top_k: int = 3,
    min_alpha_z: float = 0.0,
    max_pos_weight: float = 0.10,
    max_stretch_z: float | None = 2.0,
    weighting: str = "alpha_tilt",
) -> dict:
    if has_run_date(conn, eval_date_str):
        _, ending_val = compute_portfolio_state(
            conn,
            panel_df[panel_df["date"] == eval_date_str],
            cash_balance=cash_balance,
        )
        return {
            "date": eval_date_str,
            "skipped_duplicate": True,
            "review_df": pd.DataFrame(),
            "dca_plan": pd.DataFrame(),
            "ending_portfolio_value": round(ending_val, 2),
            "cash_balance": round(cash_balance, 2),
        }

    latest_slice = panel_df[panel_df["date"] == eval_date_str].copy()
    review_df = review_open_tax_lots(conn, latest_slice, as_of_date_str=eval_date_str)

    if auto_execute_exits and not review_df.empty:
        for _, lot_row in review_df[review_df["review_flag"] == "REVIEW_TRIM_OR_EXIT"].iterrows():
            cash_balance += sell_lot_fifo(
                conn=conn,
                lot_id=int(lot_row["lot_id"]),
                sell_date_str=eval_date_str,
                sell_price=float(lot_row["close_adj"]),
            )

    holdings_val, total_val = compute_portfolio_state(conn, latest_slice, cash_balance=cash_balance)
    dca_plan = get_tuned_weekly_dca_plan(
        latest_panel_df=latest_slice,
        weekly_budget=weekly_budget,
        current_holdings_value=holdings_val,
        total_portfolio_value=total_val,
        top_k=top_k,
        min_alpha_z=min_alpha_z,
        max_pos_weight=max_pos_weight,
        max_stretch_z=max_stretch_z,
        weighting=weighting,
    )
    record_dca_buys(conn, dca_plan, buy_date_str=eval_date_str)
    _, ending_val = compute_portfolio_state(conn, latest_slice, cash_balance=cash_balance)
    record_weekly_run(conn, eval_date_str, weekly_budget, ending_val, cash_balance)

    return {
        "date": eval_date_str,
        "skipped_duplicate": False,
        "review_df": review_df,
        "dca_plan": dca_plan,
        "ending_portfolio_value": round(ending_val, 2),
        "cash_balance": round(cash_balance, 2),
    }