"""
Sign-reversal strategy and performance measurement.

Rule (unoptimised, exactly as specified in the paper's strategy section):

    r_overnight > 0  ->  short at 09:30
    r_overnight < 0  ->  long  at 09:30
    r_overnight == 0 ->  flat

Exit at 09:45, 10:00, 10:15 or 10:30. One trade per symbol per session.

The threshold argument exists only for the robustness ladder; the headline
replication always runs at threshold 0.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import (
    COST_BPS_PER_SIDE,
    EXITS,
    POSITION_SIZE,
    TRADING_DAYS_PER_YEAR,
    ZERO_OVERNIGHT_IS_FLAT,
)


def build_trades(
    panel: pd.DataFrame,
    exit_time: str,
    threshold_bps: float = 0.0,
    cost_bps_per_side: float = COST_BPS_PER_SIDE,
) -> pd.DataFrame:
    """Generate the trade ledger for one exit and one threshold."""
    col = f"r_0930_{exit_time.replace(':', '')}"
    if col not in panel.columns:
        raise KeyError(f"panel has no column {col} for exit {exit_time}")

    df = panel.dropna(subset=["r_overnight", col]).copy()

    thresh = threshold_bps / 1e4
    direction = -np.sign(df["r_overnight"])
    if ZERO_OVERNIGHT_IS_FLAT:
        direction = direction.where(df["r_overnight"] != 0.0, 0.0)

    active = df["r_overnight"].abs() >= thresh if thresh > 0 else pd.Series(True, index=df.index)
    position = (direction * POSITION_SIZE).where(active, 0.0)

    gross = position * df[col]
    round_trip_cost = 2.0 * cost_bps_per_side / 1e4
    cost = np.where(position != 0.0, round_trip_cost, 0.0)

    out = pd.DataFrame(
        {
            "symbol": df["symbol"].to_numpy(),
            "session": df["session"].to_numpy(),
            "exit_time": exit_time,
            "threshold_bps": threshold_bps,
            "r_overnight": df["r_overnight"].to_numpy(),
            "r_intraday": df[col].to_numpy(),
            "position": position.to_numpy(),
            "ret_gross": gross.to_numpy(),
            "cost": cost,
            "ret_net": (gross.to_numpy() - cost),
            "is_active": (position != 0.0).to_numpy(),
        }
    )
    if "vix_prior_close" in df.columns:
        out["vix_prior_close"] = df["vix_prior_close"].to_numpy()
    if "year" in df.columns:
        out["year"] = df["year"].to_numpy()
    return out


# --------------------------------------------------------------------------
# Performance metrics
# --------------------------------------------------------------------------


def max_drawdown(returns: pd.Series) -> float:
    """Maximum drawdown of the compounded equity curve, as a positive fraction."""
    r = returns.dropna()
    if r.empty:
        return np.nan
    equity = (1.0 + r).cumprod()
    peak = equity.cummax()
    return float((1.0 - equity / peak).max())


def profit_factor(returns: pd.Series) -> float:
    r = returns.dropna()
    gains = r[r > 0].sum()
    losses = -r[r < 0].sum()
    if losses == 0:
        return np.inf if gains > 0 else np.nan
    return float(gains / losses)


def newey_west_tstat(returns: pd.Series) -> tuple[float, float]:
    """HAC t-statistic and p-value for a zero-mean null on the return series."""
    import statsmodels.api as sm

    from replication import newey_west_lags

    r = returns.dropna()
    n = len(r)
    if n < 30:
        return np.nan, np.nan
    lags = newey_west_lags(n)
    model = sm.OLS(r.to_numpy(), np.ones(n)).fit(
        cov_type="HAC", cov_kwds={"maxlags": lags, "use_correction": True}
    )
    return float(model.tvalues[0]), float(model.pvalues[0])


def performance_summary(
    trades: pd.DataFrame,
    ret_col: str = "ret_net",
    active_only: bool = True,
) -> dict:
    """Full performance block for one trade ledger.

    `active_only` decides whether flat days count as zero-return observations.
    Trade statistics (hit rate, profit factor) use active trades only; the
    Sharpe ratio uses the full daily series including flat days, because that is
    the return an investor running the rule actually experiences.
    """
    if trades.empty:
        return {k: np.nan for k in _SUMMARY_KEYS}

    daily = trades.groupby("session", as_index=True)[ret_col].mean()
    active = trades[trades["is_active"]][ret_col] if active_only else trades[ret_col]

    n_days = int(len(daily))
    mean = float(daily.mean())
    std = float(daily.std(ddof=1))
    sharpe = float(mean / std * np.sqrt(TRADING_DAYS_PER_YEAR)) if std > 0 else np.nan
    tstat, pval = newey_west_tstat(daily)

    return {
        "n_days": n_days,
        "n_trades": int(trades["is_active"].sum()),
        "participation": float(trades["is_active"].mean()),
        "mean_bps": mean * 1e4,
        "median_bps": float(daily.median()) * 1e4,
        "std_bps": std * 1e4,
        "sharpe_annual": sharpe,
        "ann_return_pct": mean * TRADING_DAYS_PER_YEAR * 100.0,
        "hit_rate": float((active > 0).mean()) if len(active) else np.nan,
        "profit_factor": profit_factor(active),
        "max_drawdown": max_drawdown(daily),
        "t_stat_nw": tstat,
        "p_value_nw": pval,
    }


_SUMMARY_KEYS = (
    "n_days",
    "n_trades",
    "participation",
    "mean_bps",
    "median_bps",
    "std_bps",
    "sharpe_annual",
    "ann_return_pct",
    "hit_rate",
    "profit_factor",
    "max_drawdown",
    "t_stat_nw",
    "p_value_nw",
)


def daily_returns(
    trades: pd.DataFrame, ret_col: str = "ret_net"
) -> pd.Series:
    """Equal-weight daily return series across whatever symbols are present."""
    if trades.empty:
        return pd.Series(dtype=float)
    return trades.groupby("session")[ret_col].mean().sort_index()


def run_strategy_grid(
    panel: pd.DataFrame,
    exits: tuple[str, ...] = EXITS,
    thresholds: tuple[float, ...] = (0.0,),
    cost_bps_per_side: float = COST_BPS_PER_SIDE,
    by_symbol: bool = True,
    label: str = "",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate the strategy over an exit x threshold grid.

    Returns (summary table, concatenated trade ledger).
    """
    summaries, ledgers = [], []

    for threshold in thresholds:
        for exit_time in exits:
            trades = build_trades(
                panel, exit_time, threshold_bps=threshold, cost_bps_per_side=cost_bps_per_side
            )
            ledgers.append(trades)

            scopes = [("ALL", trades)]
            if by_symbol:
                scopes += [(sym, grp) for sym, grp in trades.groupby("symbol", sort=True)]

            for scope, sub in scopes:
                for ret_col, tag in (("ret_gross", "gross"), ("ret_net", "net")):
                    summaries.append(
                        {
                            "sample": label,
                            "scope": scope,
                            "exit_time": exit_time,
                            "threshold_bps": threshold,
                            "basis": tag,
                            **performance_summary(sub, ret_col=ret_col),
                        }
                    )

    summary = pd.DataFrame(summaries)
    ledger = pd.concat(ledgers, ignore_index=True) if ledgers else pd.DataFrame()
    return summary, ledger
