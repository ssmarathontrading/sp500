# Deviations from Iwanaga & Sakemoto (2025)

Every departure from the paper, and every choice the paper does not pin down,
is recorded here. Nothing is silently substituted.

## Status of the source paper

The full text could not be retrieved in this environment: SSRN returns HTTP 403
to automated fetches. The methodology implemented here is therefore built from

1. the study specification supplied by the requester, and
2. the paper's public abstract and an independent research summary, which
   confirm the core design — US equities, overnight moves unwinding within the
   first 30 minutes after the open, effect strongest in high volatility,
   weakening after the 2010s, and a first-half-hour reversal strategy reported
   at roughly 8% annual excess return with Sharpe above one.

**Consequence:** this is a replication of the paper's *stated design*, not a
line-by-line reproduction of its estimation code. Where the paper may specify
something narrower, the choice made here is listed below. If the PDF can be
supplied, each item can be checked against it directly.

## Sample and universe

| Item | Paper | Here | Reason |
|---|---|---|---|
| Sample period | Long historical sample incl. GFC and COVID | Most recent ~5 years | Specified by the requester. Materially narrows the test: the paper's strongest results come from high-volatility episodes (2008-09, early 2020) that fall outside this window, and it explicitly reports the effect weakening after the 2010s. A weak result here is therefore *consistent* with the paper, not necessarily a failure to replicate. |
| Universe | SPY headline, US index ETFs, plus international ETFs as a negative control | SPY, IWM, QQQ, DIA, MDY | Specified. The international negative control is not run, so the paper's cross-sectional contrast is not replicated. |
| Holdout | None | Final 6 months withheld | Added by the requester. Not part of the paper. |

## Measurement

| Item | Choice | Reason |
|---|---|---|
| Bar labelling | All feeds normalised to **start-labelled** 15-min bars; price at 09:45 is the close of the 09:30 bar | Mislabelling shifts every return by one bar. Enforced at the data boundary in `provider.normalise_bars`. |
| Prior close | Close of the last bar of the previous session | Consolidated official closing prices may differ slightly from the last-bar close. Flagged rather than corrected. |
| Incomplete sessions | Dropped whole | A missing 10:15 print more often signals a bad session than a tradeable one. Counts reported in `panel_diagnostics.csv`. |
| Half days | Retained, flagged | Every primary exit is at or before 10:30 and so is unaffected by a 13:00 close. |

## Estimation

| Item | Choice | Reason |
|---|---|---|
| HAC bandwidth | Automatic, `floor(4*(T/100)^(2/9))` | A rule rather than a judgement call, so lag length cannot be tuned. |
| Pooled regression | Reported alongside per-symbol | The five ETFs are near-duplicate exposures. Pooled t-stats are an upper bound on independent evidence, not five confirmations. Stated in the report itself. |

## Strategy

| Item | Choice | Reason |
|---|---|---|
| Transaction costs | **Imposed, not replicated.** 1.0 bp per side (2 bp round trip); results reported gross *and* net; sensitivity at 0/0.5/1/2/5 bp | The paper's cost assumption is not in the abstract. Reporting gross keeps the replication of the paper's own statistics uncontaminated by this choice. |
| Sizing | ±1 unit notional, no vol scaling | The specified rule is a sign rule. Any scaling would be an extension. |
| Zero overnight return | Flat | Degenerate case; affects a negligible number of sessions. |
| Long/short asymmetry | Not separately tested in the primary run | The paper reports the effect is strongest on the long side. This is a known untested implication, deliberately left out of the frozen grid rather than added post hoc. |

## Volatility regime

| Item | Choice | Reason |
|---|---|---|
| Regime variable | **Prior-day** VIX close, terciles | Prior close, not same-day, so the regime label is knowable at 09:30 and the split stays implementable rather than look-ahead. |
| Breakpoints | Estimated on training data only, applied unchanged to holdout | Prevents the holdout from influencing any parameter. |
| Regime span | A 5-year window may not contain a genuine high-volatility regime comparable to 2008 or March 2020 | The "high" tercile here is high *relative to this sample*, not high in the paper's sense. This limits the regime test's power to confirm the paper's central conditioning result. |

## Multiple testing

The threshold ladder (0/20/40/60/80/100 bp) × 4 exits = 24 cells is treated as
one family. Bonferroni, Holm and Benjamini–Hochberg are all reported, and the
Deflated Sharpe Ratio is computed with `n_trials = 24` using the observed
spread of Sharpe ratios across those trials.

This count covers only the trials run *inside this study*. It does not and
cannot absorb the >1,300 conditional cells examined in the earlier exploratory
work. Switching to a pre-registered published hypothesis is what addresses
that; the correction arithmetic here does not.

## What this design cannot establish

- Five overlapping US equity ETFs are close to one bet observed five times.
  Agreement across them is largely mechanical and is not independent
  confirmation.
- Without the international ETF control, the paper's key falsification test is
  absent.
- A 5-year window that excludes the paper's strongest regimes has limited power
  to reject the paper's own claims. Failure to find the effect here should be
  read as "not present in this window", not "the paper is wrong".
