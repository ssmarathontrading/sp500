"""
Primary replication: the intraday-reversal regression.

    r_intraday(t, h) = alpha + beta * r_overnight(t) + e(t)

estimated by OLS with Newey-West HAC standard errors, for each symbol and each
horizon h in {09:45, 10:00, 10:15, 10:30}.

The paper's claim is beta < 0: overnight moves unwind after the open.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from config import (
    CONFIDENCE_LEVEL,
    INTRADAY_HORIZONS,
    NEWEY_WEST_AUTO_BANDWIDTH,
    NEWEY_WEST_FIXED_LAGS,
)


def newey_west_lags(n_obs: int) -> int:
    """Automatic HAC bandwidth, floor(4 * (T/100)^(2/9)).

    A rule rather than a choice, so the lag length cannot be tuned to taste.
    """
    if not NEWEY_WEST_AUTO_BANDWIDTH:
        return NEWEY_WEST_FIXED_LAGS
    return int(np.floor(4.0 * (max(n_obs, 1) / 100.0) ** (2.0 / 9.0)))


def regress_hac(y: pd.Series, x: pd.Series) -> dict:
    """Single-regressor OLS with Newey-West errors."""
    frame = pd.concat([y.rename("y"), x.rename("x")], axis=1).dropna()
    n = len(frame)
    if n < 30:
        return {
            "n_obs": n,
            "alpha": np.nan,
            "alpha_t": np.nan,
            "beta": np.nan,
            "beta_se": np.nan,
            "beta_t": np.nan,
            "beta_p": np.nan,
            "beta_ci_low": np.nan,
            "beta_ci_high": np.nan,
            "r_squared": np.nan,
            "nw_lags": np.nan,
        }

    lags = newey_west_lags(n)
    design = sm.add_constant(frame[["x"]], has_constant="add")
    model = sm.OLS(frame["y"], design).fit(
        cov_type="HAC", cov_kwds={"maxlags": lags, "use_correction": True}
    )

    alpha_level = 1.0 - CONFIDENCE_LEVEL
    ci = model.conf_int(alpha=alpha_level)

    return {
        "n_obs": n,
        "alpha": float(model.params["const"]),
        "alpha_t": float(model.tvalues["const"]),
        "beta": float(model.params["x"]),
        "beta_se": float(model.bse["x"]),
        "beta_t": float(model.tvalues["x"]),
        "beta_p": float(model.pvalues["x"]),
        "beta_ci_low": float(ci.loc["x", 0]),
        "beta_ci_high": float(ci.loc["x", 1]),
        "r_squared": float(model.rsquared),
        "nw_lags": lags,
    }


def run_regressions(
    panel: pd.DataFrame,
    horizons: tuple[str, ...] = INTRADAY_HORIZONS,
    label: str = "",
) -> pd.DataFrame:
    """Run the primary regression for every symbol x horizon cell."""
    rows = []
    for symbol, grp in panel.groupby("symbol", sort=True):
        for horizon in horizons:
            col = f"r_0930_{horizon.replace(':', '')}"
            if col not in grp.columns:
                continue
            res = regress_hac(grp[col], grp["r_overnight"])
            rows.append({"sample": label, "symbol": symbol, "horizon": horizon, **res})

    return pd.DataFrame(rows)


def pooled_regression(panel: pd.DataFrame, label: str = "") -> pd.DataFrame:
    """Pooled regression across symbols, per horizon.

    Reported alongside the per-symbol results because the five ETFs track
    heavily overlapping exposures; the pooled t-stats are therefore an upper
    bound on independent evidence, not five separate confirmations.
    """
    rows = []
    for horizon in INTRADAY_HORIZONS:
        col = f"r_0930_{horizon.replace(':', '')}"
        if col not in panel.columns:
            continue
        res = regress_hac(panel[col], panel["r_overnight"])
        rows.append({"sample": label, "symbol": "POOLED", "horizon": horizon, **res})
    return pd.DataFrame(rows)


def summarise_overnight(panel: pd.DataFrame) -> pd.DataFrame:
    """Descriptive statistics for the overnight and intraday return series."""
    cols = ["r_overnight"] + [f"r_0930_{h.replace(':', '')}" for h in INTRADAY_HORIZONS]
    rows = []
    for symbol, grp in panel.groupby("symbol", sort=True):
        for col in cols:
            if col not in grp.columns:
                continue
            s = grp[col].dropna()
            rows.append(
                {
                    "symbol": symbol,
                    "series": col,
                    "n": len(s),
                    "mean_bps": s.mean() * 1e4,
                    "median_bps": s.median() * 1e4,
                    "std_bps": s.std(ddof=1) * 1e4,
                    "skew": s.skew(),
                    "excess_kurtosis": s.kurtosis(),
                    "min_bps": s.min() * 1e4,
                    "max_bps": s.max() * 1e4,
                    "pct_positive": (s > 0).mean(),
                }
            )
    return pd.DataFrame(rows)
