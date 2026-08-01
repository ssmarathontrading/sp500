# Intraday Time Series Reversal — replication

Replication of Iwanaga, Y. & Sakemoto, R. (2025), *Intraday Time Series
Reversal*, SSRN 5807282.

**Status: pipeline complete, frozen, and self-tested. Awaiting market data.**

The Massive plugin is not available in this session (no plugins installed, no
market-data connector, no provider credentials), so no real bars have been
retrieved. Everything that does not depend on the data is finished.

## Why the code was written first

The study's central control is that no rule may be tuned after seeing results,
and the holdout may not be inspected until every rule is frozen. Writing and
freezing the entire pipeline *before* any data exists is the strongest possible
version of that control: there is no opportunity to have tuned anything,
because there was nothing to tune against.

`config.py` holds every discretionary choice and emits a fingerprint hash that
is stamped into every report. If the config changes after a holdout run, the
fingerprint changes and the run is identifiable as compromised.

## Layout

| File | Role |
|---|---|
| `config.py` | Every frozen parameter. The single place discretion lives. |
| `provider.py` | Ingestion contract, bar normalisation, month cache, coverage/resume |
| `panel.py` | Daily observation panel; train/holdout split |
| `replication.py` | Primary regression, Newey–West HAC |
| `strategy.py` | Sign-reversal strategy, trade ledger, performance metrics |
| `robustness.py` | LOYO, year-by-year, expanding window, VIX regime, thresholds, costs |
| `validation.py` | Block bootstrap, permutation test, multiple testing, deflated Sharpe |
| `report.py` | CSV / Excel / markdown exports |
| `run_all.py` | Orchestrator; enforces holdout-last ordering |
| `selftest.py` | Synthetic-data proof that the pipeline works |
| `DEVIATIONS.md` | Every departure from the paper |

## Self-test

```
python selftest.py
```

Generates synthetic bars containing a planted reversal coefficient and checks
that the pipeline recovers it. Current result:

- planted β = −0.35, recovered −0.349 to −0.360 across the five symbols
- β accumulates monotonically 09:45 → 10:30, as the construction implies
- permutation test: p = 0.003 with the effect present, p = 0.36 once the
  day-level pairing is scrambled
- bootstrap CI brackets the sample mean
- on data generated with **no** effect, max |t| across all cells = 1.03

So a null result on real data can be read as a fact about markets rather than a
bug. The synthetic Sharpe figures are meaningless by construction and are not
research output.

## Supplying data

The analysis reads from a month-per-file cache, which is what makes a large
retrieval restartable under Massive's per-request limits:

```
data/raw/bars/<SYMBOL>/<YYYY-MM>.csv     ts,open,high,low,close,volume
data/raw/vix_daily.csv                   date,close
```

`ts` may carry an offset or be naive US/Eastern; both are normalised. Bars may
be start- or end-labelled — pass `label=` to `provider.write_month`, because
getting this wrong silently shifts every return by 15 minutes.

`provider.coverage_report(symbol, start, end)` lists exactly which months are
present, missing, or empty, so an interrupted pull resumes rather than
restarts.

Needed: 5 years of 15-minute bars covering at least 09:30–16:00 ET for SPY,
IWM, QQQ, DIA, MDY, plus daily VIX closes.

## Running

```
python run_all.py --no-holdout   # training only; holdout stays sealed
python run_all.py                # full study including holdout
```

Outputs land in `outputs/`: the three reports, the daily-observation CSV, the
trade CSV, the robustness CSV, and the Excel workbook.
