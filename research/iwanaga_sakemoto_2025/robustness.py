"""
Robustness tests. Training sample only.

    - leave-one-year-out
    - year by year
    - rolling expanding window
    - VIX regime (low / medium / high)
    - threshold sensitivity (20/40/60/80/100 bp)

None of these are selection devices. They exist to show how stable the effect
is across cuts of the training data; the headline rule does not change based on
what they say.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import (
    COST_BPS_PER_SIDE,
    EXITS,
    EXPANDING_MIN_OBS,
    INTRADAY_HORIZONS,
    THRESHOLD_GRID_BPS,
    VIX_REGIME_LABELS,
    VIX_REGIME_QUANTILES,
)
from replication import regress_hac
from strategy import build_trades, performance_summary


def _cell(panel: pd.DataFrame, scope: str, cut: str, value: str) -> list[dict]:
    """Regression + strategy statistics for one slice of the panel."""
    rows = []
    for horizon in INTRADAY_HORIZONS:
        col = f"r_0930_{horizon.replace(':', '')}"
        if col not in panel.columns:
            continue
        reg = regress_hac(panel[col], panel["r_overnight"])
        trades = build_trades(panel, horizon, threshold_bps=0.0)
        perf = performance_summary(trades, ret_col="ret_net")
        rows.append(
            {
                "test": cut,
                "cut_value": value,
                "scope": scope,
                "horizon": horizon,
                **{f"reg_{k}": v for k, v in reg.items()},
                **{f"perf_{k}": v for k, v in perf.items()},
            }
        )
    return rows


# --------------------------------------------------------------------------
# Year-based tests
# --------------------------------------------------------------------------


def year_by_year(panel: pd.DataFrame, by_symbol: bool = True) -> pd.DataFrame:
    rows = []
    for year, grp in panel.groupby("year", sort=True):
        rows += _cell(grp, "ALL", "year_by_year", str(year))
        if by_symbol:
            for sym, sub in grp.groupby("symbol", sort=True):
                rows += _cell(sub, sym, "year_by_year", str(year))
    return pd.DataFrame(rows)


def leave_one_year_out(panel: pd.DataFrame, by_symbol: bool = True) -> pd.DataFrame:
    """Refit with each calendar year removed.

    If one year carries the entire result, dropping it will show up here as a
    collapse in beta and t-stat. That was the failure mode of the earlier
    exploratory work, where most of the strength came from 2022.
    """
    rows = []
    years = sorted(panel["year"].unique())
    for year in years:
        grp = panel[panel["year"] != year]
        rows += _cell(grp, "ALL", "leave_one_year_out", f"ex_{year}")
        if by_symbol:
            for sym, sub in grp.groupby("symbol", sort=True):
                rows += _cell(sub, sym, "leave_one_year_out", f"ex_{year}")
    return pd.DataFrame(rows)


def expanding_window(
    panel: pd.DataFrame,
    min_obs: int = EXPANDING_MIN_OBS,
    step: int = 21,
) -> pd.DataFrame:
    """Re-estimate beta on an expanding window to show parameter drift.

    Stepped monthly rather than daily: consecutive daily refits on an expanding
    window are almost perfectly collinear, so a daily series would imply far
    more information than it carries.
    """
    rows = []
    for symbol, grp in panel.groupby("symbol", sort=True):
        grp = grp.sort_values("session").reset_index(drop=True)
        for end in range(min_obs, len(grp) + 1, step):
            window = grp.iloc[:end]
            for horizon in INTRADAY_HORIZONS:
                col = f"r_0930_{horizon.replace(':', '')}"
                if col not in window.columns:
                    continue
                reg = regress_hac(window[col], window["r_overnight"])
                rows.append(
                    {
                        "test": "expanding_window",
                        "cut_value": str(window["session"].iloc[-1].date()),
                        "scope": symbol,
                        "horizon": horizon,
                        "window_obs": end,
                        **{f"reg_{k}": v for k, v in reg.items()},
                    }
                )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# VIX regimes
# --------------------------------------------------------------------------


def fit_vix_breakpoints(train_panel: pd.DataFrame) -> tuple[float, float]:
    """Tercile breakpoints of prior-day VIX, estimated on TRAINING data only."""
    vix = train_panel["vix_prior_close"].dropna()
    if vix.empty:
        return (np.nan, np.nan)
    lo, hi = vix.quantile(list(VIX_REGIME_QUANTILES)).to_numpy()
    return float(lo), float(hi)


def label_vix_regime(panel: pd.DataFrame, breakpoints: tuple[float, float]) -> pd.Series:
    lo, hi = breakpoints
    if np.isnan(lo) or np.isnan(hi):
        return pd.Series(index=panel.index, dtype=object)
    v = panel["vix_prior_close"]
    return pd.Series(
        np.select(
            [v <= lo, (v > lo) & (v <= hi), v > hi],
            list(VIX_REGIME_LABELS),
            default=None,
        ),
        index=panel.index,
        dtype=object,
    )


def vix_regime(panel: pd.DataFrame, breakpoints: tuple[float, float]) -> pd.DataFrame:
    work = panel.copy()
    work["vix_regime"] = label_vix_regime(work, breakpoints)
    work = work.dropna(subset=["vix_regime"])

    rows = []
    for regime, grp in work.groupby("vix_regime", sort=False):
        rows += _cell(grp, "ALL", "vix_regime", str(regime))
        for sym, sub in grp.groupby("symbol", sort=True):
            rows += _cell(sub, sym, "vix_regime", str(regime))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Threshold sensitivity
# --------------------------------------------------------------------------


def threshold_sensitivity(
    panel: pd.DataFrame,
    thresholds: tuple[float, ...] = THRESHOLD_GRID_BPS,
    exits: tuple[str, ...] = EXITS,
    cost_bps_per_side: float = COST_BPS_PER_SIDE,
) -> pd.DataFrame:
    """Strategy performance across the frozen threshold ladder.

    Reported as a surface. A result that only exists at one rung of the ladder
    is a warning sign, not a finding.
    """
    rows = []
    for threshold in thresholds:
        for exit_time in exits:
            trades = build_trades(
                panel, exit_time, threshold_bps=threshold, cost_bps_per_side=cost_bps_per_side
            )
            for scope, sub in [("ALL", trades)] + list(trades.groupby("symbol", sort=True)):
                for ret_col, tag in (("ret_gross", "gross"), ("ret_net", "net")):
                    rows.append(
                        {
                            "test": "threshold_sensitivity",
                            "cut_value": f"{threshold:.0f}bp",
                            "scope": scope,
                            "horizon": exit_time,
                            "basis": tag,
                            **{f"perf_{k}": v for k, v in performance_summary(sub, ret_col=ret_col).items()},
                        }
                    )
    return pd.DataFrame(rows)


def cost_sensitivity(
    panel: pd.DataFrame,
    cost_grid: tuple[float, ...],
    exits: tuple[str, ...] = EXITS,
) -> pd.DataFrame:
    rows = []
    for cost in cost_grid:
        for exit_time in exits:
            trades = build_trades(panel, exit_time, threshold_bps=0.0, cost_bps_per_side=cost)
            for scope, sub in [("ALL", trades)] + list(trades.groupby("symbol", sort=True)):
                rows.append(
                    {
                        "test": "cost_sensitivity",
                        "cut_value": f"{cost:g}bp_per_side",
                        "scope": scope,
                        "horizon": exit_time,
                        "basis": "net",
                        **{f"perf_{k}": v for k, v in performance_summary(sub, ret_col="ret_net").items()},
                    }
                )
    return pd.DataFrame(rows)


def run_all_robustness(
    train_panel: pd.DataFrame,
    cost_grid: tuple[float, ...],
) -> tuple[pd.DataFrame, tuple[float, float]]:
    """Every robustness test, stacked into one long table."""
    breakpoints = fit_vix_breakpoints(train_panel)
    parts = [
        year_by_year(train_panel),
        leave_one_year_out(train_panel),
        expanding_window(train_panel),
        threshold_sensitivity(train_panel),
        cost_sensitivity(train_panel, cost_grid),
    ]
    if not np.isnan(breakpoints[0]):
        parts.append(vix_regime(train_panel, breakpoints))

    parts = [p for p in parts if not p.empty]
    return pd.concat(parts, ignore_index=True), breakpoints
