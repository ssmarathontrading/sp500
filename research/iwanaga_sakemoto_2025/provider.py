"""
Data ingestion contract and loader.

The Massive plugin is an agent-side tool, not a Python library, so retrieval
and analysis are deliberately decoupled:

    Massive query  ->  data/raw/bars/<SYMBOL>/<YYYY-MM>.csv  ->  loader below

That staging boundary is what makes the retrieval restartable. Massive imposes
a small per-request SQL budget, rejects multi-statement SQL, and expires
temporary workspaces after inactivity, so a five-year pull has to be issued as
many small queries. Each month lands in its own file the moment it arrives, and
`coverage_report` tells the caller exactly which months are still missing, so an
interrupted retrieval resumes instead of restarting.

Expected CSV schema (one file per symbol-month, 15-minute bars):

    ts,open,high,low,close,volume

`ts` may be either an ISO timestamp with offset, or a naive timestamp already in
US/Eastern. Both are normalised on load. Bars may be start- or end-labelled;
see `normalise_bars`.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from datetime import date

import pandas as pd

from config import BAR_MINUTES, EXCHANGE_TZ, RAW_BARS_DIR

REQUIRED_COLUMNS = ("ts", "open", "high", "low", "close", "volume")


# --------------------------------------------------------------------------
# Normalisation
# --------------------------------------------------------------------------


def normalise_bars(df: pd.DataFrame, label: str = "start") -> pd.DataFrame:
    """Return bars indexed by a tz-aware US/Eastern START-of-bar timestamp.

    `label` describes the convention of the incoming data:
      "start" - a bar stamped 09:30 covers [09:30, 09:45)
      "end"   - a bar stamped 09:45 covers [09:30, 09:45)

    Everything downstream assumes start-labelling, so end-labelled feeds are
    shifted back by one bar width here. Getting this wrong silently shifts every
    return by 15 minutes, so the convention is explicit at the boundary rather
    than inferred.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"bar frame is missing required columns: {missing}")

    out = df.loc[:, list(REQUIRED_COLUMNS)].copy()
    ts = pd.to_datetime(out["ts"], utc=True, errors="coerce")

    if ts.isna().any():
        # Retry as naive-Eastern before giving up, since some feeds omit offsets.
        naive = pd.to_datetime(out["ts"], errors="coerce")
        if naive.isna().any():
            bad = int(naive.isna().sum())
            raise ValueError(f"{bad} bar timestamps could not be parsed")
        ts = naive.dt.tz_localize(EXCHANGE_TZ, ambiguous="infer", nonexistent="shift_forward")
        ts = ts.dt.tz_convert("UTC")

    out["ts"] = ts.dt.tz_convert(EXCHANGE_TZ)

    if label == "end":
        out["ts"] = out["ts"] - pd.Timedelta(minutes=BAR_MINUTES)
    elif label != "start":
        raise ValueError(f"unknown bar label convention: {label!r}")

    for col in ("open", "high", "low", "close", "volume"):
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out = out.dropna(subset=["open", "high", "low", "close"])
    out = out.drop_duplicates(subset=["ts"], keep="last")
    out = out.sort_values("ts").reset_index(drop=True)
    out["session"] = out["ts"].dt.date
    return out


# --------------------------------------------------------------------------
# Cache layout
# --------------------------------------------------------------------------


def month_path(symbol: str, year: int, month: int) -> "object":
    return RAW_BARS_DIR / symbol.upper() / f"{year:04d}-{month:02d}.csv"


def write_month(symbol: str, year: int, month: int, df: pd.DataFrame, label: str = "start") -> "object":
    """Persist one symbol-month of bars. Safe to call repeatedly."""
    path = month_path(symbol, year, month)
    path.parent.mkdir(parents=True, exist_ok=True)
    normalise_bars(df, label=label).drop(columns=["session"]).to_csv(path, index=False)
    return path


def expected_months(start: date, end: date) -> list[tuple[int, int]]:
    periods = pd.period_range(start=start, end=end, freq="M")
    return [(p.year, p.month) for p in periods]


@dataclass
class Coverage:
    symbol: str
    present: list[tuple[int, int]]
    missing: list[tuple[int, int]]
    empty: list[tuple[int, int]]

    @property
    def complete(self) -> bool:
        return not self.missing and not self.empty


def coverage_report(symbol: str, start: date, end: date) -> Coverage:
    """Which symbol-months are already cached, missing, or cached-but-empty.

    This is the resume point for a partial Massive retrieval.
    """
    present: list[tuple[int, int]] = []
    missing: list[tuple[int, int]] = []
    empty: list[tuple[int, int]] = []

    for year, month in expected_months(start, end):
        path = month_path(symbol, year, month)
        if not path.exists():
            missing.append((year, month))
            continue
        try:
            n = sum(1 for _ in path.open()) - 1
        except OSError:
            missing.append((year, month))
            continue
        (present if n > 0 else empty).append((year, month))

    return Coverage(symbol=symbol.upper(), present=present, missing=missing, empty=empty)


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------


def load_bars(symbol: str, start: date | None = None, end: date | None = None) -> pd.DataFrame:
    """Load every cached month for `symbol`, normalised and concatenated."""
    sym_dir = RAW_BARS_DIR / symbol.upper()
    if not sym_dir.exists():
        raise FileNotFoundError(
            f"no cached bars for {symbol}. Run the Massive retrieval step first; "
            f"expected files under {sym_dir}"
        )

    files = sorted(sym_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"{sym_dir} exists but contains no month files")

    frames = []
    for path in files:
        chunk = pd.read_csv(path)
        if chunk.empty:
            warnings.warn(f"empty bar file: {path}", stacklevel=2)
            continue
        frames.append(chunk)

    if not frames:
        raise ValueError(f"all cached bar files for {symbol} are empty")

    bars = normalise_bars(pd.concat(frames, ignore_index=True), label="start")

    if start is not None:
        bars = bars[bars["session"] >= start]
    if end is not None:
        bars = bars[bars["session"] <= end]

    return bars.reset_index(drop=True)


def load_vix_daily() -> pd.DataFrame:
    """Daily VIX closes used by the volatility-regime robustness test.

    Accepts either a dedicated daily file (data/raw/vix_daily.csv with columns
    date,close) or intraday VIX bars cached under the normal bar layout.
    """
    daily_path = RAW_BARS_DIR.parent / "vix_daily.csv"
    if daily_path.exists():
        vix = pd.read_csv(daily_path)
        cols = {c.lower(): c for c in vix.columns}
        if "date" not in cols or "close" not in cols:
            raise ValueError(f"{daily_path} must have columns date,close")
        out = pd.DataFrame(
            {
                "session": pd.to_datetime(vix[cols["date"]]).dt.date,
                "vix_close": pd.to_numeric(vix[cols["close"]], errors="coerce"),
            }
        )
        return out.dropna().drop_duplicates("session").sort_values("session").reset_index(drop=True)

    bars = load_bars("VIX")
    out = bars.groupby("session", as_index=False)["close"].last()
    return out.rename(columns={"close": "vix_close"})
