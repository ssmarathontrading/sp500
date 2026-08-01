"""
End-to-end runner.

    python run_all.py            # full study, writes everything to outputs/
    python run_all.py --no-holdout   # training only, holdout left untouched

Ordering is enforced: the holdout is only touched in the final stage, after
every training-side number has already been written to disk.
"""

from __future__ import annotations

import argparse
import json

import pandas as pd

from config import (
    COST_BPS_PER_SIDE,
    COST_SENSITIVITY_BPS_PER_SIDE,
    DSR_N_TRIALS,
    EXITS,
    HOLDOUT_LOCK,
    HOLDOUT_MONTHS,
    OUTPUT_DIR,
    SAMPLE_YEARS,
    SYMBOLS,
    THRESHOLD_GRID_BPS,
)
from panel import build_full_panel, split_train_holdout
from replication import pooled_regression, run_regressions, summarise_overnight
from report import (
    write_csvs,
    write_holdout_report,
    write_replication_report,
    write_validation_report,
    write_workbook,
)
from robustness import run_all_robustness
from strategy import daily_returns, run_strategy_grid
from validation import (
    circular_block_bootstrap,
    correct_multiple_testing,
    deflated_sharpe_ratio,
    permutation_test,
)


def main(run_holdout: bool = True) -> dict:
    tables: dict[str, pd.DataFrame] = {}

    # ---- Stage 1: panel -------------------------------------------------
    panel, diagnostics = build_full_panel(SYMBOLS)
    train, holdout, meta = split_train_holdout(panel, SAMPLE_YEARS, HOLDOUT_MONTHS)

    tables["daily_observations"] = pd.concat(
        [train.assign(split="train"), holdout.assign(split="holdout")], ignore_index=True
    )
    tables["panel_diagnostics"] = diagnostics

    # ---- Stage 2: replication (training) --------------------------------
    descriptives = summarise_overnight(train)
    regressions = run_regressions(train, label="train")
    pooled = pooled_regression(train, label="train")
    strat_summary, strat_trades = run_strategy_grid(train, label="train")

    tables["descriptive_stats"] = descriptives
    tables["regressions_train"] = pd.concat([regressions, pooled], ignore_index=True)
    tables["strategy_summary_train"] = strat_summary
    tables["trades_train"] = strat_trades

    write_replication_report(meta, diagnostics, descriptives, regressions, pooled, strat_summary)

    # ---- Stage 3: robustness (training only) ----------------------------
    robustness, vix_breakpoints = run_all_robustness(train, COST_SENSITIVITY_BPS_PER_SIDE)
    tables["robustness_results"] = robustness

    # ---- Stage 4: statistical validation (training only) ----------------
    grid_summary, _ = run_strategy_grid(
        train, exits=EXITS, thresholds=THRESHOLD_GRID_BPS, by_symbol=False, label="train"
    )
    corrected = correct_multiple_testing(grid_summary)
    tables["multiple_testing"] = corrected

    boot_rows, perm_rows, dsr_rows = [], [], []
    net_trial_sharpes = grid_summary[grid_summary["basis"] == "net"]["sharpe_annual"]

    for exit_time in EXITS:
        trades = strat_trades[
            (strat_trades["exit_time"] == exit_time) & (strat_trades["threshold_bps"] == 0.0)
        ]
        for ret_col, basis in (("ret_gross", "gross"), ("ret_net", "net")):
            series = daily_returns(trades, ret_col=ret_col)
            boot_rows.append(
                {"exit_time": exit_time, "basis": basis, **circular_block_bootstrap(series)}
            )
            dsr_rows.append(
                {
                    "exit_time": exit_time,
                    "basis": basis,
                    **deflated_sharpe_ratio(
                        series, n_trials=DSR_N_TRIALS, trial_sharpes=net_trial_sharpes
                    ),
                }
            )
        perm_rows.append(permutation_test(train, exit_time, cost_bps_per_side=COST_BPS_PER_SIDE))

    tables["bootstrap"] = pd.DataFrame(boot_rows)
    tables["permutation"] = pd.DataFrame(perm_rows)
    tables["deflated_sharpe"] = pd.DataFrame(dsr_rows)

    write_validation_report(
        meta,
        robustness,
        tables["bootstrap"],
        tables["permutation"],
        corrected,
        tables["deflated_sharpe"],
        vix_breakpoints,
    )

    # ---- Stage 5: holdout (LAST — rules already frozen and written) -----
    if run_holdout:
        hold_reg = run_regressions(holdout, label="holdout")
        hold_pooled = pooled_regression(holdout, label="holdout")
        hold_summary, hold_trades = run_strategy_grid(holdout, label="holdout")

        tables["regressions_holdout"] = pd.concat([hold_reg, hold_pooled], ignore_index=True)
        tables["strategy_summary_holdout"] = hold_summary
        tables["trades_holdout"] = hold_trades

        comparison = _compare(strat_summary, hold_summary, regressions, hold_reg)
        tables["train_vs_holdout"] = comparison

        write_holdout_report(meta, regressions, hold_reg, strat_summary, hold_summary, comparison)

    # ---- Stage 6: exports -----------------------------------------------
    tables["trades"] = pd.concat(
        [t for t in (tables.get("trades_train"), tables.get("trades_holdout")) if t is not None],
        ignore_index=True,
    )

    write_csvs(tables)
    workbook = write_workbook(tables)
    (OUTPUT_DIR / "run_meta.json").write_text(
        json.dumps(
            {**meta, "config_fingerprint": HOLDOUT_LOCK.fingerprint(),
             "cost_bps_per_side": COST_BPS_PER_SIDE,
             "vix_breakpoints": list(vix_breakpoints)},
            indent=2,
        )
    )

    print(f"wrote workbook: {workbook}")
    print(json.dumps(meta, indent=2))
    return tables


def _compare(
    train_perf: pd.DataFrame,
    hold_perf: pd.DataFrame,
    train_reg: pd.DataFrame,
    hold_reg: pd.DataFrame,
) -> pd.DataFrame:
    keys = ["scope", "exit_time", "basis"]
    perf = train_perf.merge(hold_perf, on=keys, suffixes=("_train", "_holdout"))
    cols = keys + [
        c
        for base in ("n_days", "mean_bps", "sharpe_annual", "hit_rate", "profit_factor",
                     "max_drawdown", "t_stat_nw")
        for c in (f"{base}_train", f"{base}_holdout")
    ]
    perf = perf.loc[:, [c for c in cols if c in perf.columns]]

    reg = train_reg.merge(hold_reg, on=["symbol", "horizon"], suffixes=("_train", "_holdout"))
    reg = reg.loc[:, ["symbol", "horizon", "beta_train", "beta_holdout",
                      "beta_t_train", "beta_t_holdout", "r_squared_train", "r_squared_holdout"]]
    reg["scope"] = reg["symbol"]
    reg["exit_time"] = reg["horizon"]
    reg["basis"] = "regression"

    return pd.concat([perf, reg], ignore_index=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-holdout", action="store_true", help="skip the holdout stage")
    args = parser.parse_args()
    main(run_holdout=not args.no_holdout)
