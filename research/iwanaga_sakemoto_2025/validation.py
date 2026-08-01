"""
Statistical validation.

    - circular block bootstrap (20-day blocks) on the daily strategy return
    - permutation test preserving calendar structure
    - Newey-West HAC inference (in replication.py / strategy.py)
    - multiple-testing correction across the threshold x exit grid
    - Deflated Sharpe Ratio

The block bootstrap and the permutation test answer different questions and
both are reported. The bootstrap asks how uncertain the mean is given the
series' own dependence; the permutation asks whether the day-level pairing of
overnight to intraday returns carries any information at all.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from config import (
    BOOTSTRAP_BLOCK_DAYS,
    BOOTSTRAP_REPS,
    CONFIDENCE_LEVEL,
    DSR_N_TRIALS,
    MULTIPLE_TESTING_METHODS,
    PERMUTATION_REPS,
    RANDOM_SEED,
    TRADING_DAYS_PER_YEAR,
)


# --------------------------------------------------------------------------
# Circular block bootstrap
# --------------------------------------------------------------------------


def circular_block_bootstrap(
    returns: pd.Series,
    block: int = BOOTSTRAP_BLOCK_DAYS,
    reps: int = BOOTSTRAP_REPS,
    seed: int = RANDOM_SEED,
) -> dict:
    """Block bootstrap of the mean and Sharpe of a daily return series.

    Circular blocks so every observation has equal resampling probability;
    20-day blocks preserve dependence out to roughly a trading month.
    """
    r = returns.dropna().to_numpy(dtype=float)
    n = len(r)
    if n < block * 2:
        return {
            "n_obs": n,
            "mean_bps": np.nan,
            "boot_mean_ci_low_bps": np.nan,
            "boot_mean_ci_high_bps": np.nan,
            "boot_sharpe_ci_low": np.nan,
            "boot_sharpe_ci_high": np.nan,
            "boot_p_mean_le_zero": np.nan,
        }

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    extended = np.concatenate([r, r[: block]])

    starts = rng.integers(0, n, size=(reps, n_blocks))
    offsets = np.arange(block)
    idx = (starts[:, :, None] + offsets[None, None, :]) % n
    samples = extended[idx].reshape(reps, -1)[:, :n]

    means = samples.mean(axis=1)
    stds = samples.std(axis=1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        sharpes = np.where(stds > 0, means / stds * np.sqrt(TRADING_DAYS_PER_YEAR), np.nan)

    alpha = 1.0 - CONFIDENCE_LEVEL
    lo_q, hi_q = alpha / 2.0 * 100.0, (1.0 - alpha / 2.0) * 100.0

    return {
        "n_obs": n,
        "mean_bps": float(r.mean() * 1e4),
        "boot_mean_ci_low_bps": float(np.percentile(means, lo_q) * 1e4),
        "boot_mean_ci_high_bps": float(np.percentile(means, hi_q) * 1e4),
        "boot_sharpe_ci_low": float(np.nanpercentile(sharpes, lo_q)),
        "boot_sharpe_ci_high": float(np.nanpercentile(sharpes, hi_q)),
        # One-sided bootstrap evidence against a non-positive mean.
        "boot_p_mean_le_zero": float((means <= 0).mean()),
    }


# --------------------------------------------------------------------------
# Permutation test
# --------------------------------------------------------------------------


def permutation_test(
    panel: pd.DataFrame,
    exit_time: str,
    reps: int = PERMUTATION_REPS,
    seed: int = RANDOM_SEED,
    cost_bps_per_side: float = 0.0,
) -> dict:
    """Permute overnight returns within calendar year, per symbol.

    Shuffling within year keeps the sample's calendar structure and its
    year-to-year volatility regime intact, so the null distribution is not
    contaminated by, say, moving a 2022-sized overnight move into 2024. What is
    destroyed is only the day-level pairing the strategy claims to exploit.
    """
    col = f"r_0930_{exit_time.replace(':', '')}"
    work = panel.dropna(subset=["r_overnight", col]).copy()
    if work.empty:
        return {"observed_mean_bps": np.nan, "perm_p_value": np.nan, "perm_reps": 0}

    cost = 2.0 * cost_bps_per_side / 1e4

    def mean_return(overnight: np.ndarray, intraday: np.ndarray) -> float:
        pos = -np.sign(overnight)
        return float((pos * intraday - np.where(pos != 0, cost, 0.0)).mean())

    overnight = work["r_overnight"].to_numpy(dtype=float)
    intraday = work[col].to_numpy(dtype=float)
    observed = mean_return(overnight, intraday)

    # Permutation blocks: symbol x year.
    keys = (work["symbol"].astype(str) + "_" + work["year"].astype(str)).to_numpy()
    groups = [np.flatnonzero(keys == k) for k in pd.unique(keys)]

    rng = np.random.default_rng(seed)
    null = np.empty(reps, dtype=float)
    shuffled = overnight.copy()

    for i in range(reps):
        for g in groups:
            shuffled[g] = rng.permutation(overnight[g])
        null[i] = mean_return(shuffled, intraday)

    # Two-sided, with the observed value included in the null count.
    p = (np.sum(np.abs(null) >= abs(observed)) + 1) / (reps + 1)

    return {
        "exit_time": exit_time,
        "observed_mean_bps": observed * 1e4,
        "perm_null_mean_bps": float(null.mean() * 1e4),
        "perm_null_std_bps": float(null.std(ddof=1) * 1e4),
        "perm_p_value": float(p),
        "perm_reps": reps,
    }


# --------------------------------------------------------------------------
# Multiple testing
# --------------------------------------------------------------------------


def correct_multiple_testing(
    frame: pd.DataFrame,
    p_col: str = "p_value_nw",
    methods: tuple[str, ...] = MULTIPLE_TESTING_METHODS,
) -> pd.DataFrame:
    """Apply Bonferroni / Holm / Benjamini-Hochberg across the whole grid.

    The grid is the family. Every threshold x exit cell that was looked at is
    counted, including the ones that did not work.
    """
    from statsmodels.stats.multitest import multipletests

    out = frame.copy()
    mask = out[p_col].notna()
    if not mask.any():
        for m in methods:
            out[f"p_{m}"] = np.nan
            out[f"reject_{m}"] = False
        return out

    pvals = out.loc[mask, p_col].to_numpy(dtype=float)
    for method in methods:
        reject, adjusted, _, _ = multipletests(pvals, alpha=0.05, method=method)
        out.loc[mask, f"p_{method}"] = adjusted
        out.loc[mask, f"reject_{method}"] = reject
    return out


# --------------------------------------------------------------------------
# Deflated Sharpe Ratio
# --------------------------------------------------------------------------


def expected_max_sharpe(n_trials: int, sharpe_variance: float) -> float:
    """Expected maximum Sharpe under the null of zero true skill.

    Bailey & Lopez de Prado (2014), the benchmark that the observed Sharpe must
    beat before it counts as evidence of anything.
    """
    if n_trials < 2 or sharpe_variance <= 0:
        return 0.0
    euler = 0.5772156649015329
    z1 = stats.norm.ppf(1.0 - 1.0 / n_trials)
    z2 = stats.norm.ppf(1.0 - 1.0 / (n_trials * np.e))
    return float(np.sqrt(sharpe_variance) * ((1 - euler) * z1 + euler * z2))


def deflated_sharpe_ratio(
    returns: pd.Series,
    n_trials: int = DSR_N_TRIALS,
    sharpe_variance: float | None = None,
    trial_sharpes: pd.Series | None = None,
) -> dict:
    """Probabilistic and deflated Sharpe ratios for a daily return series.

    `sharpe_variance` is the variance of the (non-annualised) Sharpe ratios
    across the trials actually run. If `trial_sharpes` is supplied it is
    computed from them, which is the honest version: it uses the real spread of
    the search rather than an assumed one.
    """
    r = returns.dropna().to_numpy(dtype=float)
    n = len(r)
    if n < 30:
        return {k: np.nan for k in ("sharpe_daily", "sharpe_annual", "psr", "dsr", "sr_benchmark")}

    mean, std = r.mean(), r.std(ddof=1)
    if std <= 0:
        return {k: np.nan for k in ("sharpe_daily", "sharpe_annual", "psr", "dsr", "sr_benchmark")}

    sr = mean / std
    skew = float(stats.skew(r))
    kurt = float(stats.kurtosis(r, fisher=False))

    if sharpe_variance is None:
        if trial_sharpes is not None and len(trial_sharpes.dropna()) > 1:
            # Trial Sharpes arrive annualised; bring them back to daily units.
            daily_trials = trial_sharpes.dropna() / np.sqrt(TRADING_DAYS_PER_YEAR)
            sharpe_variance = float(daily_trials.var(ddof=1))
        else:
            sharpe_variance = 0.0

    sr_benchmark = expected_max_sharpe(n_trials, sharpe_variance)

    def _prob(threshold: float) -> float:
        denom = np.sqrt(max(1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr**2, 1e-12))
        return float(stats.norm.cdf((sr - threshold) * np.sqrt(n - 1) / denom))

    return {
        "n_obs": n,
        "sharpe_daily": float(sr),
        "sharpe_annual": float(sr * np.sqrt(TRADING_DAYS_PER_YEAR)),
        "skew": skew,
        "kurtosis": kurt,
        "n_trials": n_trials,
        "sharpe_variance_across_trials": float(sharpe_variance),
        "sr_benchmark": sr_benchmark,
        "psr": _prob(0.0),
        "dsr": _prob(sr_benchmark),
    }
