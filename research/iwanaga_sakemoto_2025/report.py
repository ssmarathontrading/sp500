"""Export layer: CSVs, Excel workbook, and markdown reports."""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from config import (
    COST_BPS_PER_SIDE,
    HOLDOUT_LOCK,
    HOLDOUT_MONTHS,
    OUTPUT_DIR,
    SAMPLE_YEARS,
    SYMBOLS,
    THRESHOLD_GRID_BPS,
)


def write_csvs(tables: dict[str, pd.DataFrame]) -> list[str]:
    written = []
    for name, df in tables.items():
        if df is None or df.empty:
            continue
        path = OUTPUT_DIR / f"{name}.csv"
        df.to_csv(path, index=False)
        written.append(str(path))
    return written


def write_workbook(tables: dict[str, pd.DataFrame], filename: str = "iwanaga_sakemoto_replication.xlsx") -> str:
    """One sheet per table. Sheet names are truncated to Excel's 31-char limit."""
    path = OUTPUT_DIR / filename
    with pd.ExcelWriter(path, engine="xlsxwriter") as writer:
        for name, df in tables.items():
            if df is None or df.empty:
                continue
            sheet = name[:31]
            out = df.copy()
            for col in out.columns:
                if pd.api.types.is_datetime64_any_dtype(out[col]):
                    out[col] = out[col].dt.strftime("%Y-%m-%d")
            out.to_excel(writer, sheet_name=sheet, index=False)

            worksheet = writer.sheets[sheet]
            for i, col in enumerate(out.columns):
                width = min(max(len(str(col)) + 2, 12), 28)
                worksheet.set_column(i, i, width)
            worksheet.freeze_panes(1, 0)
    return str(path)


def _fmt(df: pd.DataFrame, cols: list[str] | None = None, n: int | None = None) -> str:
    if df is None or df.empty:
        return "_(no rows)_"
    view = df if cols is None else df.loc[:, [c for c in cols if c in df.columns]]
    if n is not None:
        view = view.head(n)
    return view.round(4).to_markdown(index=False)


def run_header(meta: dict) -> str:
    return (
        f"- Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}\n"
        f"- Config fingerprint: `{HOLDOUT_LOCK.fingerprint()}`\n"
        f"- Universe: {', '.join(SYMBOLS)}\n"
        f"- Sample window: {SAMPLE_YEARS}y ending {meta.get('last_session')}\n"
        f"- Training: {meta.get('train_first')} to {meta.get('train_last')} "
        f"({meta.get('n_train')} symbol-sessions)\n"
        f"- Holdout: {meta.get('holdout_first')} to {meta.get('holdout_last')} "
        f"({meta.get('n_holdout')} symbol-sessions, {HOLDOUT_MONTHS} months)\n"
        f"- Costs: {COST_BPS_PER_SIDE} bp per side\n"
    )


def write_replication_report(
    meta: dict,
    diagnostics: pd.DataFrame,
    descriptives: pd.DataFrame,
    regressions: pd.DataFrame,
    pooled: pd.DataFrame,
    strategy_summary: pd.DataFrame,
) -> str:
    reg_cols = ["symbol", "horizon", "n_obs", "beta", "beta_se", "beta_t", "beta_p",
                "beta_ci_low", "beta_ci_high", "r_squared", "nw_lags"]
    perf_cols = ["scope", "exit_time", "basis", "n_days", "mean_bps", "median_bps",
                 "sharpe_annual", "hit_rate", "profit_factor", "max_drawdown", "t_stat_nw"]

    body = f"""# Replication Report — Iwanaga & Sakemoto (2025), *Intraday Time Series Reversal*

{run_header(meta)}

## 1. Panel construction

Daily observations are built from 15-minute bars, one row per symbol-session,
carrying prior close, 09:30 open, 09:45, 10:00, 10:15, 10:30 and the session
close. Sessions missing any required print are dropped whole.

{_fmt(diagnostics)}

## 2. Descriptive statistics

{_fmt(descriptives)}

## 3. Primary regression

`r_intraday = alpha + beta * r_overnight`, OLS with Newey–West HAC standard
errors (automatic bandwidth). The paper's claim is beta < 0.

### Per symbol

{_fmt(regressions, reg_cols)}

### Pooled across symbols

{_fmt(pooled, reg_cols)}

Pooled t-statistics are an upper bound on independent evidence: the five ETFs
track heavily overlapping US equity exposure, so they are close to one bet
observed five times, not five bets.

## 4. Strategy replication (no threshold, no optimisation)

Short the open when the overnight return was positive, long it when negative,
exit at each of the four horizons.

{_fmt(strategy_summary, perf_cols)}
"""
    path = OUTPUT_DIR / "01_replication_report.md"
    path.write_text(body)
    return str(path)


def write_validation_report(
    meta: dict,
    robustness: pd.DataFrame,
    bootstrap: pd.DataFrame,
    permutation: pd.DataFrame,
    corrected: pd.DataFrame,
    dsr: pd.DataFrame,
    vix_breakpoints: tuple[float, float],
) -> str:
    body = f"""# Validation Report

{run_header(meta)}

All tests in this report were run on the **training sample only**. The holdout
was not read at any point while these results were produced.

## 1. Robustness

VIX tercile breakpoints (fitted on training data only): low <= {vix_breakpoints[0]:.2f}
< medium <= {vix_breakpoints[1]:.2f} < high.

### Year by year

{_fmt(robustness[robustness['test'] == 'year_by_year'],
      ['cut_value', 'scope', 'horizon', 'reg_beta', 'reg_beta_t', 'reg_r_squared',
       'perf_mean_bps', 'perf_sharpe_annual', 'perf_t_stat_nw'])}

### Leave one year out

{_fmt(robustness[robustness['test'] == 'leave_one_year_out'],
      ['cut_value', 'scope', 'horizon', 'reg_beta', 'reg_beta_t', 'reg_r_squared',
       'perf_mean_bps', 'perf_sharpe_annual', 'perf_t_stat_nw'])}

### VIX regime

{_fmt(robustness[robustness['test'] == 'vix_regime'],
      ['cut_value', 'scope', 'horizon', 'reg_beta', 'reg_beta_t',
       'perf_mean_bps', 'perf_sharpe_annual', 'perf_t_stat_nw'])}

### Threshold sensitivity

Grid: {', '.join(f'{t:.0f}bp' for t in THRESHOLD_GRID_BPS)}. Reported as a
surface; no rung of this ladder is selected as a headline result.

{_fmt(robustness[robustness['test'] == 'threshold_sensitivity'],
      ['cut_value', 'scope', 'horizon', 'basis', 'perf_n_trades', 'perf_mean_bps',
       'perf_sharpe_annual', 'perf_hit_rate', 'perf_t_stat_nw'])}

### Cost sensitivity

{_fmt(robustness[robustness['test'] == 'cost_sensitivity'],
      ['cut_value', 'scope', 'horizon', 'perf_mean_bps', 'perf_sharpe_annual',
       'perf_t_stat_nw'])}

### Expanding window

Monthly-stepped expanding-window betas (first {len(robustness)} rows of the
full table are in `robustness_results.csv`).

{_fmt(robustness[robustness['test'] == 'expanding_window'],
      ['cut_value', 'scope', 'horizon', 'window_obs', 'reg_beta', 'reg_beta_t'], n=40)}

## 2. Block bootstrap (20-day circular blocks)

{_fmt(bootstrap)}

## 3. Permutation test (within symbol x calendar year)

{_fmt(permutation)}

## 4. Multiple-testing correction across the threshold x exit grid

{_fmt(corrected, ['scope', 'exit_time', 'threshold_bps', 'basis', 'mean_bps',
                  'sharpe_annual', 't_stat_nw', 'p_value_nw', 'p_bonferroni',
                  'p_holm', 'p_fdr_bh', 'reject_fdr_bh'])}

## 5. Deflated Sharpe Ratio

{_fmt(dsr)}
"""
    path = OUTPUT_DIR / "02_validation_report.md"
    path.write_text(body)
    return str(path)


def write_holdout_report(
    meta: dict,
    train_reg: pd.DataFrame,
    hold_reg: pd.DataFrame,
    train_perf: pd.DataFrame,
    hold_perf: pd.DataFrame,
    comparison: pd.DataFrame,
) -> str:
    reg_cols = ["symbol", "horizon", "n_obs", "beta", "beta_t", "beta_ci_low",
                "beta_ci_high", "r_squared"]
    perf_cols = ["scope", "exit_time", "basis", "n_days", "mean_bps", "sharpe_annual",
                 "hit_rate", "profit_factor", "max_drawdown", "t_stat_nw"]

    body = f"""# Holdout Report

{run_header(meta)}

Every rule was frozen in `config.py` (fingerprint `{HOLDOUT_LOCK.fingerprint()}`)
before this file was produced. No parameter was changed after these results
were seen.

## 1. Regression — training vs holdout

### Training

{_fmt(train_reg, reg_cols)}

### Holdout

{_fmt(hold_reg, reg_cols)}

## 2. Strategy — training vs holdout

### Training

{_fmt(train_perf, perf_cols)}

### Holdout

{_fmt(hold_perf, perf_cols)}

## 3. Side-by-side comparison

{_fmt(comparison)}
"""
    path = OUTPUT_DIR / "03_holdout_report.md"
    path.write_text(body)
    return str(path)
