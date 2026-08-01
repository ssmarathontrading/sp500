"""
Pipeline self-test on SYNTHETIC data with a known answer.

This does NOT produce research results and its output is never reported as
such. It exists to prove that the machinery recovers a reversal coefficient it
was given, and finds nothing when there is nothing to find — so that when real
data arrives, a null result can be read as a fact about markets rather than a
bug in the code.

    python selftest.py
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import panel as panel_mod
import provider as provider_mod
from config import EXITS, SYMBOLS

SESSION_BARS = [f"{h:02d}:{m:02d}" for h in range(9, 16) for m in (0, 15, 30, 45)]
SESSION_BARS = [t for t in SESSION_BARS if "09:30" <= t <= "15:45"]

TRUE_BETA = -0.35


def synth_symbol(
    symbol: str,
    sessions: pd.DatetimeIndex,
    true_beta: float,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """15-minute bars whose first-30-minute return reverses the overnight gap.

    Construction: the open-to-10:30 return is `true_beta * r_overnight` plus
    noise, spread evenly across the first four bars, so every horizon carries a
    known fraction of the effect.
    """
    rows = []
    price = 100.0
    n_first = 4  # 09:30, 09:45, 10:00, 10:15 -> prices at 09:45..10:30

    for sess in sessions:
        prior_close = price
        r_on = rng.normal(0.0, 0.0045)
        open_px = prior_close * (1.0 + r_on)

        target = true_beta * r_on + rng.normal(0.0, 0.0022)
        step = target / n_first

        px = open_px
        for i, bar in enumerate(SESSION_BARS):
            bar_open = px
            if i < n_first:
                px = px * (1.0 + step + rng.normal(0.0, 0.0004))
            else:
                px = px * (1.0 + rng.normal(0.0, 0.0009))
            rows.append(
                {
                    "ts": pd.Timestamp(f"{sess.date()} {bar}", tz="America/New_York"),
                    "open": bar_open,
                    "high": max(bar_open, px) * 1.0002,
                    "low": min(bar_open, px) * 0.9998,
                    "close": px,
                    "volume": float(rng.integers(1e5, 1e6)),
                }
            )
        price = px

    return pd.DataFrame(rows)


def build_synthetic_cache(root: Path, true_beta: float, years: int = 6) -> None:
    rng = np.random.default_rng(7)
    sessions = pd.bdate_range(end=pd.Timestamp("2026-07-31"), periods=years * 252)

    for symbol in SYMBOLS:
        bars = synth_symbol(symbol, sessions, true_beta, rng)
        bars["ym"] = bars["ts"].dt.strftime("%Y-%m")
        for ym, grp in bars.groupby("ym"):
            path = root / symbol / f"{ym}.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            grp.drop(columns=["ym"]).to_csv(path, index=False)

    vix = pd.DataFrame(
        {
            "date": sessions.date,
            "close": 12.0 + np.abs(rng.normal(0, 5, len(sessions))).cumsum() % 25,
        }
    )
    vix.to_csv(root.parent / "vix_daily.csv", index=False)


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="iwsak_selftest_"))
    raw = tmp / "bars"
    raw.mkdir(parents=True)

    # Point the loader at the synthetic cache instead of the real one.
    provider_mod.RAW_BARS_DIR = raw
    panel_mod.load_bars = provider_mod.load_bars

    failures: list[str] = []
    try:
        print(f"building synthetic cache in {raw} (true beta = {TRUE_BETA})")
        build_synthetic_cache(raw, TRUE_BETA)

        from panel import build_full_panel, split_train_holdout
        from replication import run_regressions
        from strategy import daily_returns, run_strategy_grid
        from validation import circular_block_bootstrap, permutation_test

        panel, diagnostics = build_full_panel(SYMBOLS)
        print(f"panel rows: {len(panel)}")
        print(diagnostics.to_string(index=False))

        train, holdout, meta = split_train_holdout(panel, 5, 6)
        print(f"train={len(train)} holdout={len(holdout)}")
        print(f"train {meta['train_first']}..{meta['train_last']}  "
              f"holdout {meta['holdout_first']}..{meta['holdout_last']}")

        if len(train) == 0 or len(holdout) == 0:
            failures.append("train/holdout split produced an empty side")

        # --- check 1: beta is recovered at the right sign and magnitude ---
        reg = run_regressions(train, label="selftest")
        beta_1030 = reg[reg["horizon"] == "10:30"]["beta"]
        print("\nrecovered beta at 10:30 by symbol:")
        print(reg[reg["horizon"] == "10:30"][["symbol", "beta", "beta_t", "r_squared", "n_obs"]]
              .round(4).to_string(index=False))

        if not ((beta_1030 - TRUE_BETA).abs() < 0.08).all():
            failures.append(f"beta at 10:30 not recovered within 0.08 of {TRUE_BETA}")

        # Partial horizons should carry a fraction of the full effect, and the
        # effect should build monotonically toward 10:30.
        by_h = reg.groupby("horizon")["beta"].mean()
        if not (by_h["09:45"] > by_h["10:00"] > by_h["10:15"] > by_h["10:30"]):
            failures.append(f"beta did not accumulate monotonically: {by_h.to_dict()}")

        # --- check 2: the strategy makes money on a known reversal ---
        summary, trades = run_strategy_grid(train, label="selftest")
        head = summary[(summary["scope"] == "ALL") & (summary["basis"] == "gross")]
        print("\nstrategy (gross, all symbols):")
        print(head[["exit_time", "mean_bps", "sharpe_annual", "hit_rate", "t_stat_nw"]]
              .round(3).to_string(index=False))

        if not (head["mean_bps"] > 0).all():
            failures.append("strategy failed to profit from a known reversal")

        # --- check 3: significance vanishes when the pairing is destroyed ---
        perm = permutation_test(train, "10:30", reps=400)
        print(f"\npermutation p at 10:30 (true effect present): {perm['perm_p_value']:.4f}")
        if perm["perm_p_value"] > 0.05:
            failures.append("permutation test missed a real effect")

        shuffled = train.copy()
        rng = np.random.default_rng(1)
        shuffled["r_overnight"] = rng.permutation(shuffled["r_overnight"].to_numpy())
        perm_null = permutation_test(shuffled, "10:30", reps=400)
        print(f"permutation p at 10:30 (pairing destroyed): {perm_null['perm_p_value']:.4f}")
        if perm_null["perm_p_value"] < 0.01:
            failures.append("permutation test flagged a false effect on scrambled data")

        # --- check 4: bootstrap runs and brackets the sample mean ---
        series = daily_returns(trades[trades["exit_time"] == "10:30"], ret_col="ret_gross")
        boot = circular_block_bootstrap(series, reps=2000)
        print(f"bootstrap mean {boot['mean_bps']:.3f}bp "
              f"CI [{boot['boot_mean_ci_low_bps']:.3f}, {boot['boot_mean_ci_high_bps']:.3f}]")
        if not (boot["boot_mean_ci_low_bps"] <= boot["mean_bps"] <= boot["boot_mean_ci_high_bps"]):
            failures.append("bootstrap CI does not contain the sample mean")

        # --- check 5: no-effect data must not produce significance ---
        raw2 = tmp / "bars_null"
        raw2.mkdir(parents=True)
        provider_mod.RAW_BARS_DIR = raw2
        build_synthetic_cache(raw2, 0.0)
        null_panel, _ = build_full_panel(SYMBOLS, with_vix=False)
        null_train, _, _ = split_train_holdout(null_panel, 5, 6)
        null_reg = run_regressions(null_train, label="null")
        max_t = null_reg["beta_t"].abs().max()
        print(f"\nnull data: max |t| across all cells = {max_t:.2f}")
        if max_t > 4.0:
            failures.append(f"null data produced |t| = {max_t:.2f}; inference is miscalibrated")

    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("\n" + "=" * 60)
    if failures:
        print("SELFTEST FAILED")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("SELFTEST PASSED — pipeline recovers a known effect and rejects a null one")
    return 0


if __name__ == "__main__":
    sys.exit(main())
