"""
Construction of the daily observation panel.

One row per symbol-session, carrying the seven prices the study needs:

    prior close, 09:30 open, 09:45, 10:00, 10:15, 10:30, close

and the returns derived from them:

    r_overnight        = open_0930 / prior_close - 1
    r_0930_<hh:mm>     = p_<hh:mm> / open_0930 - 1     for 09:45..10:30

Sessions missing any required print are dropped rather than patched (see
config.DROP_INCOMPLETE_SESSIONS) and the drop is recorded, so the report can
state exactly how much of the raw sample survived.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import pandas as pd

from config import (
    BAR_MINUTES,
    DROP_INCOMPLETE_SESSIONS,
    INTRADAY_HORIZONS,
    KEEP_HALF_DAYS,
    SESSION_OPEN,
)
from provider import load_bars, load_vix_daily


@dataclass
class PanelDiagnostics:
    symbol: str
    raw_sessions: int = 0
    dropped_no_open: int = 0
    dropped_missing_obs: int = 0
    dropped_no_prior_close: int = 0
    dropped_nonpositive_price: int = 0
    half_days: int = 0
    kept_sessions: int = 0
    missing_by_time: dict[str, int] = field(default_factory=dict)

    def to_row(self) -> dict:
        return {
            "symbol": self.symbol,
            "raw_sessions": self.raw_sessions,
            "dropped_no_open": self.dropped_no_open,
            "dropped_missing_obs": self.dropped_missing_obs,
            "dropped_no_prior_close": self.dropped_no_prior_close,
            "dropped_nonpositive_price": self.dropped_nonpositive_price,
            "half_days": self.half_days,
            "kept_sessions": self.kept_sessions,
            **{f"missing_{k.replace(':', '')}": v for k, v in self.missing_by_time.items()},
        }


def _bar_start_for_observation(obs_time: str) -> str:
    """The START-labelled bar whose close is the price at `obs_time`.

    With 15-minute start-labelled bars the price at 09:45 is the close of the
    bar labelled 09:30.
    """
    t = pd.Timestamp(f"2000-01-01 {obs_time}") - pd.Timedelta(minutes=BAR_MINUTES)
    return t.strftime("%H:%M")


def build_symbol_panel(
    symbol: str,
    start: date | None = None,
    end: date | None = None,
) -> tuple[pd.DataFrame, PanelDiagnostics]:
    """Build the daily observation panel for one symbol."""
    bars = load_bars(symbol, start=start, end=end)
    diag = PanelDiagnostics(symbol=symbol.upper())

    bars = bars.copy()
    bars["clock"] = bars["ts"].dt.strftime("%H:%M")

    sessions = sorted(bars["session"].unique())
    diag.raw_sessions = len(sessions)

    # Per-session close of every bar, keyed by bar start time.
    by_session = {sess: grp for sess, grp in bars.groupby("session", sort=True)}

    # Official session close = close of the last bar of the session.
    session_close = bars.groupby("session")["close"].last()
    session_last_bar = bars.groupby("session")["clock"].last()

    open_bar = SESSION_OPEN
    obs_bar_starts = {obs: _bar_start_for_observation(obs) for obs in INTRADAY_HORIZONS}

    rows: list[dict] = []
    missing_counter = {obs: 0 for obs in INTRADAY_HORIZONS}

    for i, sess in enumerate(sessions):
        if i == 0:
            diag.dropped_no_prior_close += 1
            continue

        prior_sess = sessions[i - 1]
        prior_close = float(session_close.loc[prior_sess])

        grp = by_session[sess]
        lookup_open = grp.loc[grp["clock"] == open_bar, "open"]
        if lookup_open.empty:
            diag.dropped_no_open += 1
            continue
        open_0930 = float(lookup_open.iloc[0])

        closes = dict(zip(grp["clock"], grp["close"]))

        prices: dict[str, float] = {}
        incomplete = False
        for obs, bar_start in obs_bar_starts.items():
            if bar_start not in closes:
                missing_counter[obs] += 1
                incomplete = True
                prices[obs] = float("nan")
            else:
                prices[obs] = float(closes[bar_start])

        if incomplete and DROP_INCOMPLETE_SESSIONS:
            diag.dropped_missing_obs += 1
            continue

        day_close = float(session_close.loc[sess])
        all_prices = [prior_close, open_0930, day_close, *prices.values()]
        if any(p <= 0 for p in all_prices):
            diag.dropped_nonpositive_price += 1
            continue

        # A half day ends at 13:00; the last 15-minute bar therefore starts 12:45.
        is_half_day = str(session_last_bar.loc[sess]) < "15:45"
        if is_half_day:
            diag.half_days += 1
            if not KEEP_HALF_DAYS:
                continue

        row = {
            "symbol": symbol.upper(),
            "session": sess,
            "prior_session": prior_sess,
            "prior_close": prior_close,
            "open_0930": open_0930,
            "close": day_close,
            "is_half_day": is_half_day,
            "r_overnight": open_0930 / prior_close - 1.0,
        }
        for obs in INTRADAY_HORIZONS:
            key = obs.replace(":", "")
            row[f"p_{key}"] = prices[obs]
            row[f"r_0930_{key}"] = prices[obs] / open_0930 - 1.0

        row["r_0930_close"] = day_close / open_0930 - 1.0
        rows.append(row)

    diag.missing_by_time = missing_counter
    panel = pd.DataFrame(rows)
    diag.kept_sessions = len(panel)

    if not panel.empty:
        panel["session"] = pd.to_datetime(panel["session"])
        panel = panel.sort_values("session").reset_index(drop=True)
        panel["year"] = panel["session"].dt.year

    return panel, diag


def attach_vix(panel: pd.DataFrame) -> pd.DataFrame:
    """Attach the PRIOR session's VIX close.

    Prior close, not same-day, so the regime label is knowable at 09:30 and the
    regime split stays implementable rather than look-ahead.
    """
    vix = load_vix_daily().copy()
    vix["session"] = pd.to_datetime(vix["session"])
    vix = vix.sort_values("session")
    vix["vix_prior_close"] = vix["vix_close"].shift(1)

    out = panel.merge(
        vix[["session", "vix_prior_close"]],
        on="session",
        how="left",
        validate="many_to_one",
    )
    return out


def build_full_panel(
    symbols: tuple[str, ...],
    start: date | None = None,
    end: date | None = None,
    with_vix: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build and stack the panel for every symbol. Returns (panel, diagnostics)."""
    panels, diags = [], []
    for sym in symbols:
        p, d = build_symbol_panel(sym, start=start, end=end)
        panels.append(p)
        diags.append(d.to_row())

    panel = pd.concat([p for p in panels if not p.empty], ignore_index=True)

    if with_vix:
        try:
            panel = attach_vix(panel)
        except FileNotFoundError:
            panel["vix_prior_close"] = float("nan")

    return panel, pd.DataFrame(diags)


def split_train_holdout(
    panel: pd.DataFrame,
    sample_years: int,
    holdout_months: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Split the panel into training and holdout by calendar date.

    The boundary is derived from the data's own last session, so it is
    deterministic and requires no inspection of results.
    """
    last_session = panel["session"].max()
    sample_start = last_session - pd.DateOffset(years=sample_years)
    holdout_start = last_session - pd.DateOffset(months=holdout_months)

    in_sample = panel[panel["session"] > sample_start].copy()
    train = in_sample[in_sample["session"] <= holdout_start].copy()
    holdout = in_sample[in_sample["session"] > holdout_start].copy()

    meta = {
        "last_session": str(last_session.date()),
        "sample_start": str(sample_start.date()),
        "holdout_start": str((holdout_start + pd.Timedelta(days=1)).date()),
        "n_train": int(len(train)),
        "n_holdout": int(len(holdout)),
        "train_first": str(train["session"].min().date()) if len(train) else None,
        "train_last": str(train["session"].max().date()) if len(train) else None,
        "holdout_first": str(holdout["session"].min().date()) if len(holdout) else None,
        "holdout_last": str(holdout["session"].max().date()) if len(holdout) else None,
    }
    return train, holdout, meta
