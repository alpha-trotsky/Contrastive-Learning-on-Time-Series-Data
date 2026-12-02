# t0-gamma on heavy-tailed series: where it breaks, and a tail fix

A separate report (not part of the score-tails note). It compares The Forecasting
Company's **t0-gamma** (256M parameters, `tfc-t0==0.6.1`, Apache-2.0) with the
contrastive bank forecasters of `notes/score_tails` on the three real
heavy-tailed series of the note's Section 5.8, plus a post-release rain test set.

Full tables: [`test_bed/results/t0_report/tables.md`](../test_bed/results/t0_report/tables.md).
All numbers regenerate with the commands at the end.

---

## TL;DR

1. **t0 is a strong zero-shot forecaster here, not a weak one.** With a long context
   (1024 steps) it ties the best contrastive models on BTC returns and *beats* them on
   Peachtree Creek discharge. It loses on Jena rain, where the bank models also see
   humidity and pressure and t0 sees only past rain.
2. **It breaks in a specific way: it over-reacts to the size of the past.** After large
   pasts its upper quantiles are far too wide (rain, context 64: the outcome exceeds its
   q0.99 0.07% of the time instead of 1%); after small pasts they are too narrow. Its
   output scale is proportional to the context's standard deviation, but extremes mean-revert.
   A longer context reduces the effect, but does not remove it.
3. **Its tail extrapolation is the wrong shape for heavy-tailed data.** Beyond its
   outermost trained quantiles t0 uses exponential tails. A generalized-Pareto (power-law)
   tail, fitted on held-out in-domain data and chosen per series by a pre-registered
   validation rule, cuts the q0.999 pinball loss by **22–41% on rain** and **9% on BTC**,
   and the log loss of the 1-in-1000 event by **11–19%** (95% intervals exclude zero). On
   the stream-flow series the rule keeps t0 as shipped, which is the right call there.
4. **Its std floor is in raw input units.** Fed raw one-minute BTC log returns (std ≈ 1e-3,
   below the 0.01 floor), t0's CRPS is 14% worse than for the same series rescaled
   (context 64).
5. **As a frozen encoder, t0's embedding carries almost no information about the size of
   the future** — exactly as the note's bottleneck argument predicts for a model that
   standardizes its input. Appending t0's two scaler numbers (location, log scale) restores it.
   *(Hybrid section to be completed: runs still in progress.)*

---

## 1. Setup

**Data** (`test_bed/modalities/heavy_real.py`, as in the note): past = 64 steps, future = 16
steps, chronological train / bank / test split with gaps.

| series | step | test windows (evenly spaced) | test period |
|---|---|---|---|
| BTC/USDT log returns (Binance) | 1 min | 5000 | 2023-10 .. 2024-12 |
| Jena rain (MPI-BGC roof station) | 10 min | 5000 | 2021-08 .. 2025-12 |
| Peachtree Creek discharge (USGS 02336300) | 15 min | 5000 | 2018-05 .. 2025-12 |
| **Jena rain, post-release** | 10 min | 2209 | **2026-10-01 .. 2026-12-01** |

The post-release set comes from the station's rolling 2026 file; t0's paper was submitted on
2026-09-21, so these windows cannot be in its training data. It is normalised with the
original training statistics and scored against the original bank.
(USGS returned HTTP 503 for one day, 1990-04-01, in the training period; it is skipped.)

**t0 zero-shot.** Past of the target only, in units of the training-period RMS ("v units";
see finding 4 for why), context 64 (the note's past window) or 1024 (cut from the same
series). Recommended settings: symmetric averaging, non-negative clipping. t0 was asked for
1000 stratified quantile levels (used as marginal samples) plus extreme levels down to 1e-6.

**Contrastive comparators** (`analysis/t0_contrastive.py`, same training as
`analysis/tail_sweep.py`, 15000 steps): MLP Student-t kernel one-way (with and without the
bank energy term, λ = 10), MLP L² joint, linear log-quadratic one-way. Bank forecast over
the full bank (87k–118k futures). Seed 0 (seed 1 where finished). On the note's own metric
and test windows, our re-run of MLP Student-t one-way on rain gives −6.9% energy vs
climatology, against −4.9% in the note's results.

**Metrics**, identical for every model, on the same windows:
- **CRPS skill**: per-step CRPS, % better than climatology (the unweighted bank).
- **16-step energy score vs climatology** (%, lower is better). t0 produces per-step quantiles
  and no joint paths, so its energy score needs a copula. We report the Schaake shuffle, with
  rank dependence taken from random bank futures. Bank forecasts produce coherent 16-step
  paths natively.
- **Size**: Spearman ρ between forecast and realised future mean square, and the ratio of
  their averages (1 = right).
- **Tail calibration**: mean forecast probability of {|v_h| > t_p} divided by its frequency
  in the test period (1 = right), with t_p the (1−p) quantile of |v| over train+bank.
  The test periods differ from training: BTC 2024 is calmer, so even climatology scores 2.8 at p = 10⁻³.
- **Tail scores** for the fix: pinball loss at q0.999, and log loss of the exceedance events.

## 2. Headline comparison

CRPS skill vs climatology (%, higher is better; seed 0):

| model | BTC | rain | flow | rain, post-release |
|---|---|---|---|---|
| t0-gamma zero-shot, context 64 | +1.3 | −10.9 | +78.2 | −12.9 |
| **t0-gamma zero-shot, context 1024** | **+4.0** | +4.4 | **+78.7** | +2.2 |
| contrastive MLP, Student-t, one-way | +3.4 | +8.4 | +73.3 | +13.3 |
| contrastive MLP, Student-t, one-way + bank energy | +3.5 | +8.2 | +75.6 | +11.8 |
| contrastive MLP, L², joint | +4.1 | **+9.8** | +76.0 | **+16.3** |
| contrastive linear, log-quadratic, one-way | **+4.2** | +9.7 | +47.3 | +14.6 |

Energy score vs climatology (%, lower is better; t0 via the Schaake copula): t0 at context 1024
gets −3.6 (BTC), +4.3 (rain), −74.6 (flow); the best bank models get −4.0, −9.0, −72.5.

Reading:
- **Context matters enormously for t0.** Its patch size is 32, so a 64-step past is two tokens.
- **Rain is not a fair fight.** The bank models' past includes relative humidity and
  pressure, which predict rain onset; t0 sees only past rain. The post-release set gives the
  same ordering as the main test set, so leakage does not explain t0's numbers.
- **On flow t0 is the best model**, with tail frequencies already calibrated (≈1.0).

![size calibration](figs/t0_size_calibration.png)

*Forecast vs realised future mean square, by decile of the past mean square (rain has only
three distinct bins because most pasts are dry). The diagonal is calibrated. t0 at context 64
(blue) predicts far too large futures after large rain pasts; at context 1024 (orange)
less so; the best contrastive model (green) stays near the diagonal.*

## 3. Where t0 breaks

### 3.1 It over-reacts to the size of the past

Share of outcomes above t0's own q0.95 / q0.99 knots (nominal 5% / 1%), by size of the past
mean square (terciles of the non-zero pasts):

| series | ctx | dry past | small past | mid past | large past |
|---|---|---|---|---|---|
| BTC | 64 | — | 5.5% / 1.41% | 4.5% / 1.18% | 3.5% / 0.75% |
| BTC | 1024 | — | 5.6% / 1.39% | 4.8% / 1.23% | 4.3% / 0.91% |
| rain | 64 | 1.2% / 1.21% | 2.8% / 0.37% | 2.5% / 0.68% | **1.0% / 0.07%** |
| rain | 1024 | 1.2% / 0.79% | 3.0% / 0.84% | 3.3% / 0.87% | 2.0% / 0.27% |
| rain, post-release | 64 | 1.1% / 1.15% | 0.7% / 0.07% | 2.9% / 0.72% | 1.7% / 0.50% |

After large pasts the upper knots are too wide (outcomes rarely reach them); after small pasts
they are slightly too narrow. Mechanism (from the `tfc-t0` source): t0 standardizes the context with its
running mean and std, applies arcsinh, and maps its predictions back with the same mean
and std, so the forecast spread is proportional to the spread of the context. That is right on
average (it is why t0 gets the size of BTC futures right, Spearman 0.77–0.78), but extremes
mean-revert, so after a large past the forecast is too wide. A 1024-step context sees the
long-run level and reduces the effect.

The 99.8% interval [q0.001, q0.999] *under*-covers on average (BTC 99.5%, rain 99.1%, flow
98.5%) while the large-exceedance probabilities are over-forecast: the tails are not uniformly
too fat, they are wrong *conditionally on the size of the past*.

### 3.2 The extrapolated tail has the wrong shape

Beyond its outermost trained quantiles (0.01, 0.99) t0 uses exponential tails in data space,
`Q(u) = q99 + s·log(0.01/(1−u))` with `s = (q99 − q95)/log 5` (`t0.quantile.extend_quantile_tails`).
The note's result is that on heavy-tailed data a forecast's tail must be polynomial. Fitting a
generalized Pareto tail to the exceedances above t0's own q0.99 (Section 4) gives shape
ξ ≈ 0.3 on BTC and 0.3–0.5 on rain, i.e. power laws with tail index 2–3.5, not exponential tails.

### 3.3 The std floor is in input units

t0-gamma clamps the context std at 0.01 *in the units it is given*. One-minute BTC log
returns have std ≈ 1.1e-3. Given the raw returns instead of the same series divided by its RMS,
t0's CRPS on 1000 BTC test windows is **14% worse** at context 64 (0.348 vs 0.305) and its
q0.1–q0.9 spread 26% wider; at context 1024 the penalty is 1%. Any user forecasting small-valued
series (returns, rates, probabilities) without rescaling is affected.

## 4. Improvement: a power-law tail layer

`analysis/t0_tailfix.py`, `analysis/t0_tailselect.py`.

**Method.** Keep t0's body. Above a threshold level τ, replace its tail by a generalized
Pareto tail anchored on t0's own forecast:

    Q(u) = q_τ + σ/ξ · [((1 − u)/(1 − τ))^(−ξ) − 1],     u > τ
    σ = κ·(q_τ − q_0.5) + κ₀

(mirrored for the lower tail of BTC; for the non-negative series only the upper tail is
changed). The threshold, the exceedance probability 1 − τ and the size of the tail all come
from t0's forecast for that window; (ξ, κ, κ₀) are three numbers per tail, fitted by
maximum likelihood on 5000 **bank-period** windows that the test never touches. Variants:
τ = 0.99 (replace only t0's extrapolation rule), 0.95, 0.90.

**Choosing τ without looking at the test.** The bank-period windows are split in time; the
tails are fitted on the earlier half, and the candidate with the best tail scores on the later
half is chosen (shipped t0 and a hard clamp are candidates too). The rule chose:
BTC 64 → τ = 0.90, BTC 1024 → 0.95, rain 64 → 0.95, rain 1024 → 0.99, flow → **t0 as shipped**.

**Test results** (% change vs t0 as shipped, 95% moving-block bootstrap intervals over test windows):

| series | ctx | chosen | CRPS | pinball q0.999 | log loss, p = 10⁻² event | log loss, p = 10⁻³ event |
|---|---|---|---|---|---|---|
| BTC | 64 | τ = 0.90 | −0.2 [−0.2, −0.2] | **−9.2 [−13.4, −4.3]** | −6.8 [−9.6, −4.2] | **−18.9 [−27.8, −7.4]** |
| BTC | 1024 | τ = 0.95 | −0.0 | −2.8 [−8.0, +2.8] | −1.4 [−5.5, +2.8] | −3.3 [−17.6, +30.2] |
| rain | 64 | τ = 0.95 | **−2.4 [−3.2, −1.7]** | **−41.2 [−48.6, −32.6]** | −14.1 [−20.9, −6.7] | −13.1 [−21.0, −4.7] |
| rain | 1024 | τ = 0.99 | −0.1 [−0.1, −0.1] | **−22.4 [−29.0, −14.3]** | −13.6 [−18.1, −9.2] | −10.6 [−16.4, −0.4] |
| rain, post-release | 64 | τ = 0.95 | −1.1 [−2.7, +1.8] | −33.8 [−56.2, +36.8] | −11.0 [−27.2, +43.5] | +9.6 [−8.5, +65.3] |
| rain, post-release | 1024 | τ = 0.99 | −0.1 [−0.2, +0.1] | −32.4 [−52.9, +36.5] | −16.1 [−24.2, +3.7] | +1.6 [−12.0, +63.0] |
| flow | 64, 1024 | shipped | 0 | 0 | 0 | 0 |

![tail fix](figs/t0_tailfix.png)

*Blue: the minimal fix (power-law tail beyond q0.99 only). Orange: the variant chosen on
bank-period validation. Bars are 95% intervals; open circles mean the rule kept t0 as shipped.*

Reading:
- The fix changes the tails, not the body, so CRPS moves little except where t0's 0.99 knot itself
  was badly off (rain, context 64: −2.4%).
- **Flow is the instructive failure case for the naive fix.** Forcing a power-law tail onto flow
  gives ξ ≈ 1.2–1.6 (infinite-mean tails, driven by flash floods from baseflow where t0's spread
  is tiny) and makes the 10⁻³ event log loss 28–88% worse. The validation rule sees this on the
  bank period and keeps t0 as shipped. A tail layer needs this kind of per-series check.
- The post-release rain set (two months, 2209 windows) points the same way on the extreme
  quantile but its intervals are wide.
- This is a calibration layer using in-domain data (three parameters per tail), so "t0 + tail
  layer" is no longer zero-shot.

## 5. t0 as a frozen past encoder (Connection 2)

*In progress — to be completed when the context-1024 runs finish.*

Design: the 1024-d output of t0's transformer at the last context token (the token t0 decodes
into the next patch), frozen; (a) embedding alone, (b) embedding + t0's scaler location and
log scale. Past encoder = MLP on these features; future encoder, score (Student-t kernel,
one-way loss) and bank energy term as in the note. t0 features cost ~65 ms per window at
context 1024 on this CPU, so the hybrids train on 40 000 evenly spaced training windows; a
raw-past control is trained on the same subset.

**Linear probe of the future's size** (ridge regression on the same 40k windows, tested on the
test windows; target log mean square of the future):

| BTC features | R² | size ρ |
|---|---|---|
| past mean square only | 0.57 | 0.77 |
| raw past window | 0.49 | 0.71 |
| **t0 embedding (a)** | **−0.22** | **0.30** |
| **t0 embedding + scale (b)** | **0.60** | **0.79** |

On BTC the embedding alone does not know how big the future will be; two numbers from t0's
scaler fix it. This is the note's bottleneck prediction for an encoder that standardizes its
input. On rain, where "size" is mostly *whether it rains* (a shape pattern), (a) and (b) are
equally good and beat the raw past (R² 0.26 vs 0.20; 0.38 vs 0.30 on the post-release set).

## 6. Caveats

- One seed for most rows (a second where finished); differences of a few tenths of a
  percent in CRPS skill are within noise, and differences between rows of Section 2 are not
  bootstrapped.
- Rain gives t0 less information than the bank models (no humidity/pressure). Two runs that
  would settle it were not done: t0 with those as past covariates, and a bank model on past
  rain only.
- t0's pretraining data is not itemised. The post-release Jena set rules out leakage for rain;
  BTC 2023–24 and USGS 2018–25 could in principle be in its corpus.
- t0's energy scores depend on the copula (independent / comonotone / Schaake reported in
  `tables.md`).
- CPU only; t0 ran in float32 with the `tfc-t0` PyTorch runtime.

## 7. Reproduce

From `test_bed/` (data download needs Binance, MPI-BGC Jena and USGS; ~6 h on 4 CPU cores):

    python -m analysis.t0_prefetch_usgs
    python -m analysis.t0_zero_shot --data {btc,rain,flow,rain_fresh} --ctx {64,1024}
    python -m analysis.t0_embed     --data {rain_fresh,rain,btc,flow} --ctx {64,1024}
    python -m analysis.t0_worker            # comparators and hybrids (any number of workers)
    python -m analysis.t0_tailfix   --data {btc,rain,flow} --ctx {64,1024}
    python -m analysis.t0_tailselect
    python -m analysis.t0_probe     --data {btc,rain,flow}
    python -m analysis.t0_units
    python -m analysis.t0_summarize         # tables.md, summary.json, docs/figs/t0_*.png

The post-release Jena file is a snapshot of `https://www.bgc-jena.mpg.de/wetter/mpi_roof.zip`
saved as `data/raw/jena_live/mpi_roof_2026.zip`.
