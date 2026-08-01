"""
Frozen configuration for the replication of

    Iwanaga, Y. and Sakemoto, R. (2025), "Intraday Time Series Reversal",
    SSRN Working Paper 5807282 (26 Nov 2025).

EVERY discretionary choice in the study is declared here, and only here.

This file is intended to be frozen BEFORE any data is inspected. The holdout
rule below is only meaningful if that ordering is respected: once results have
been seen, editing this file invalidates the holdout.

Any change to this file after the first holdout evaluation must be recorded in
DEVIATIONS.md together with the reason, and the holdout must be considered
burned.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent
RAW_BARS_DIR = ROOT / "data" / "raw" / "bars"
INTERIM_DIR = ROOT / "data" / "interim"
OUTPUT_DIR = ROOT / "outputs"

for _d in (RAW_BARS_DIR, INTERIM_DIR, OUTPUT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# Universe
# --------------------------------------------------------------------------

# Primary replication universe. The paper's headline vehicle is SPY; the other
# four are US index ETFs of the same family, which is the paper's stated scope
# ("US market indices"). Anything beyond this list is an extension and must be
# run only after the primary replication is complete.
SYMBOLS: tuple[str, ...] = ("SPY", "IWM", "QQQ", "DIA", "MDY")

# Conditioning series for the volatility-regime robustness test.
VIX_SYMBOL = "VIX"

# --------------------------------------------------------------------------
# Sample construction
# --------------------------------------------------------------------------

# Length of the full study window, measured back from the last complete
# session available in the data.
SAMPLE_YEARS = 5

# Length of the untouched holdout at the end of the sample.
HOLDOUT_MONTHS = 6

# Sessions are dropped entirely if any required timestamp is missing. Partial
# imputation is deliberately not performed: a missing 10:15 print is far more
# likely to signal a bad session than a tradeable one.
DROP_INCOMPLETE_SESSIONS = True

# Half sessions (early 13:00 close) are retained, because every exit used in
# the primary tests occurs at or before 10:30 and is therefore unaffected. They
# are flagged in the panel so the close-based columns can be excluded if wanted.
KEEP_HALF_DAYS = True

# --------------------------------------------------------------------------
# Intraday clock
# --------------------------------------------------------------------------

EXCHANGE_TZ = "America/New_York"

# Bars are normalised to START-labelled 15-minute bars before use, i.e. the bar
# labelled 09:30 spans [09:30, 09:45). The price "at 09:45" is therefore the
# CLOSE of the 09:30 bar. See data/provider.py for the normalisation.
BAR_MINUTES = 15

SESSION_OPEN = "09:30"

# Observation timestamps required for every session, as clock times. Each maps
# to the close of the bar that ENDS at that time.
OBSERVATION_TIMES: tuple[str, ...] = ("09:45", "10:00", "10:15", "10:30")

# Intraday horizons measured from the 09:30 open.
INTRADAY_HORIZONS: tuple[str, ...] = OBSERVATION_TIMES

# --------------------------------------------------------------------------
# Regression specification
# --------------------------------------------------------------------------

# r_intraday = alpha + beta * r_overnight + e
#
# Newey-West HAC standard errors. The bandwidth is set by the standard
# automatic rule floor(4 * (T/100)^(2/9)) rather than a hand-picked lag, so it
# is a function of sample size only and cannot be tuned.
NEWEY_WEST_AUTO_BANDWIDTH = True
NEWEY_WEST_FIXED_LAGS = 5  # used only if NEWEY_WEST_AUTO_BANDWIDTH is False

CONFIDENCE_LEVEL = 0.95

# --------------------------------------------------------------------------
# Strategy specification
# --------------------------------------------------------------------------

# Sign-reversal rule, exactly as specified, with no threshold and no sizing:
#   r_overnight > 0  -> short at 09:30
#   r_overnight < 0  -> long  at 09:30
#   r_overnight == 0 -> no position
#
# Position is +/-1 unit of notional. Returns are simple arithmetic returns on
# that notional.
POSITION_SIZE = 1.0
ZERO_OVERNIGHT_IS_FLAT = True

# Exits evaluated for the primary strategy.
EXITS: tuple[str, ...] = OBSERVATION_TIMES

# --------------------------------------------------------------------------
# Transaction costs
# --------------------------------------------------------------------------

# NOTE (deviation): the paper's cost assumption could not be read from the
# publicly available abstract, so a cost model is imposed here rather than
# replicated. Results are reported BOTH gross and net so the replication of the
# paper's gross statistics is not contaminated by this choice.
#
# One-way cost in basis points of notional, charged on entry and on exit.
# 1.0 bp per side is a deliberately conservative retail-plus figure for the
# most liquid US index ETFs, whose quoted spreads are typically well inside it.
COST_BPS_PER_SIDE = 1.0

# Reported as sensitivity only. These are never used to select a headline
# result.
COST_SENSITIVITY_BPS_PER_SIDE: tuple[float, ...] = (0.0, 0.5, 1.0, 2.0, 5.0)

# --------------------------------------------------------------------------
# Robustness grid
# --------------------------------------------------------------------------

# Minimum absolute overnight return required to take a trade, in basis points.
# 0 is the paper's unconditional rule; the rest are the sensitivity ladder
# named in the study plan. These are reported as a grid, never optimised, and
# every statistic computed over this grid is multiple-testing corrected.
THRESHOLD_GRID_BPS: tuple[float, ...] = (0.0, 20.0, 40.0, 60.0, 80.0, 100.0)

# Volatility regimes are defined by terciles of the PRIOR session's VIX close.
# The tercile breakpoints are estimated on the TRAINING sample only and then
# applied unchanged to the holdout.
VIX_REGIME_QUANTILES: tuple[float, float] = (1 / 3, 2 / 3)
VIX_REGIME_LABELS: tuple[str, str, str] = ("low", "medium", "high")

# Expanding-window robustness: first fit uses this many trading days, then the
# window grows one day at a time.
EXPANDING_MIN_OBS = 252

# --------------------------------------------------------------------------
# Statistical validation
# --------------------------------------------------------------------------

RANDOM_SEED = 20251126  # the paper's posting date; fixed once, never re-rolled

# Circular block bootstrap on the daily strategy return series.
BOOTSTRAP_BLOCK_DAYS = 20
BOOTSTRAP_REPS = 10_000

# Permutation test. The overnight return series is permuted WITHIN calendar
# year, which preserves the calendar structure and the year-to-year volatility
# regime while destroying the day-level pairing between overnight and intraday
# returns.
PERMUTATION_REPS = 10_000
PERMUTATION_BLOCK = "year"

# Multiple-testing correction applied across the threshold x exit grid.
MULTIPLE_TESTING_METHODS: tuple[str, ...] = ("bonferroni", "holm", "fdr_bh")

# Deflated Sharpe Ratio. The number of independent trials is the size of the
# grid actually searched, declared here so it cannot be quietly shrunk later.
DSR_N_TRIALS = len(THRESHOLD_GRID_BPS) * len(EXITS)

TRADING_DAYS_PER_YEAR = 252

# --------------------------------------------------------------------------
# Holdout lock
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class HoldoutLock:
    """Guard object recording that the rules were frozen before holdout use."""

    frozen_fields: tuple[str, ...] = field(
        default=(
            "SYMBOLS",
            "SAMPLE_YEARS",
            "HOLDOUT_MONTHS",
            "OBSERVATION_TIMES",
            "EXITS",
            "THRESHOLD_GRID_BPS",
            "COST_BPS_PER_SIDE",
            "NEWEY_WEST_AUTO_BANDWIDTH",
            "VIX_REGIME_QUANTILES",
            "RANDOM_SEED",
        )
    )

    def fingerprint(self) -> str:
        """Stable hash of the frozen parameters, written into every report."""
        import hashlib
        import json

        payload = {name: globals()[name] for name in self.frozen_fields}
        blob = json.dumps(payload, sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]


HOLDOUT_LOCK = HoldoutLock()
