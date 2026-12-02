
### BTC/USDT 1-min returns

Test windows: 5000 (2023-10-21 .. 2024-12-31); exceedances in the test set: 236 step-values at p=10⁻² (test frequency 0.29·p), 12 at p=10⁻³ (0.15·p).

| model | CRPS skill vs clim. (%, ↑) | 16-step energy vs clim. (%, ↓) | size ρ (↑) | size ratio (1 = right) | tail calib. p=10⁻² (1 = right) | tail calib. p=10⁻³ |
|---|---|---|---|---|---|---|
| climatology (unweighted bank) | +0.0 | +0.0 | — | 1.18 | 1.72 | 2.80 |
| t0-gamma zero-shot, ctx 64 | +1.3 | -1.0† | 0.77 | 2.10 | 2.65 | 6.00 |
| t0-gamma zero-shot, ctx 1024 | +4.0 | -3.6† | 0.78 | 1.21 | 1.42 | 2.33 |
| contrastive MLP, Student-t, one-way | +3.4 | -3.2 | 0.74 | 1.07 | 1.39 | 1.91 |
| contrastive MLP, Student-t, one-way + bank energy | +3.5 | -3.2 | 0.77 | 0.94 | 1.11 | 1.04 |
| contrastive MLP, L2, joint | +4.1 | -3.9 | 0.78 | 1.13 | 1.63 | 2.42 |
| contrastive linear, log-quadratic, one-way | +4.2 | -4.0 | 0.79 | 0.96 | 1.08 | 1.34 |

† t0 has no joint paths; its energy score uses the Schaake shuffle (rank dependence of random bank futures). Independent / comonotone steps: ctx 64: +0.2 / +7.6, ctx 1024: -3.5 / +5.6.

**t0 as a frozen past encoder** (Student-t kernel, one-way loss; BTC/USDT 1-min returns)

| model | CRPS skill vs clim. (%, ↑) | 16-step energy vs clim. (%, ↓) | size ρ (↑) | size ratio (1 = right) | tail calib. p=10⁻² (1 = right) | tail calib. p=10⁻³ |
|---|---|---|---|---|---|---|
| raw past (control), KL | -22.5 | +24.5 | 0.64 | 1.35 | 2.35 | 2.64 |
| t0 embedding, ctx 64 (a), KL | -44.7 | +47.2 | 0.16 | 2.12 | 4.17 | 4.48 |
| t0 emb. + scale, ctx 64 (b), KL | -22.5 | +23.9 | 0.67 | 1.24 | 1.93 | 2.14 |
| t0 embedding, ctx 1024 (a), KL | — | — | — | — | — | — |
| t0 emb. + scale, ctx 1024 (b), KL | — | — | — | — | — | — |
| raw past (control), KL + bank energy | -3.3 | +4.1 | 0.63 | 0.96 | 1.12 | 0.75 |
| t0 embedding, ctx 64 (a), KL + bank energy | — | — | — | — | — | — |
| t0 emb. + scale, ctx 64 (b), KL + bank energy | — | — | — | — | — | — |
| t0 embedding, ctx 1024 (a), KL + bank energy | — | — | — | — | — | — |
| t0 emb. + scale, ctx 1024 (b), KL + bank energy | — | — | — | — | — | — |

### Jena 10-min rain (2021-07..2025-12)

Test windows: 5000 (2021-08-02 .. 2026-01-01); exceedances in the test set: 766 step-values at p=10⁻² (test frequency 0.96·p), 75 at p=10⁻³ (0.94·p).

| model | CRPS skill vs clim. (%, ↑) | 16-step energy vs clim. (%, ↓) | size ρ (↑) | size ratio (1 = right) | tail calib. p=10⁻² (1 = right) | tail calib. p=10⁻³ |
|---|---|---|---|---|---|---|
| climatology (unweighted bank) | +0.0 | +0.0 | — | 1.06 | 0.85 | 0.96 |
| t0-gamma zero-shot, ctx 64 | -10.9 | +31.7† | 0.38 | 46.73 | 2.61 | 5.47 |
| t0-gamma zero-shot, ctx 1024 | +4.4 | +4.3† | 0.31 | 6.42 | 2.40 | 3.53 |
| contrastive MLP, Student-t, one-way | +8.4 | -6.9 | 0.32 | 0.57 | 0.81 | 0.57 |
| contrastive MLP, Student-t, one-way + bank energy | +8.2 | -7.3 | 0.36 | 0.60 | 0.97 | 0.66 |
| contrastive MLP, L2, joint | +9.8 | -9.0 | 0.37 | 0.30 | 0.56 | 0.31 |
| contrastive linear, log-quadratic, one-way | +9.7 | -8.8 | 0.40 | 1.04 | 0.94 | 0.96 |

† t0 has no joint paths; its energy score uses the Schaake shuffle (rank dependence of random bank futures). Independent / comonotone steps: ctx 64: +64.3 / +2.0, ctx 1024: +21.5 / -5.5.

**t0 as a frozen past encoder** (Student-t kernel, one-way loss; Jena 10-min rain (2021-07..2025-12))

| model | CRPS skill vs clim. (%, ↑) | 16-step energy vs clim. (%, ↓) | size ρ (↑) | size ratio (1 = right) | tail calib. p=10⁻² (1 = right) | tail calib. p=10⁻³ |
|---|---|---|---|---|---|---|
| raw past (control), KL | -7.2 | +7.7 | 0.26 | 0.62 | 0.80 | 0.58 |
| t0 embedding, ctx 64 (a), KL | -13.1 | +13.0 | 0.09 | 0.76 | 1.05 | 0.76 |
| t0 emb. + scale, ctx 64 (b), KL | -17.8 | +14.8 | 0.04 | 0.89 | 1.14 | 1.01 |
| t0 embedding, ctx 1024 (a), KL | — | — | — | — | — | — |
| t0 emb. + scale, ctx 1024 (b), KL | — | — | — | — | — | — |
| raw past (control), KL + bank energy | +4.9 | -4.0 | 0.26 | 0.39 | 0.64 | 0.37 |
| t0 embedding, ctx 64 (a), KL + bank energy | +4.2 | -3.7 | 0.16 | 0.47 | 0.79 | 0.43 |
| t0 emb. + scale, ctx 64 (b), KL + bank energy | +5.7 | -4.6 | 0.12 | 0.75 | 0.99 | 0.80 |
| t0 embedding, ctx 1024 (a), KL + bank energy | — | — | — | — | — | — |
| t0 emb. + scale, ctx 1024 (b), KL + bank energy | — | — | — | — | — | — |

### Peachtree Creek 15-min discharge

Test windows: 5000 (2018-05-07 .. 2026-01-01); exceedances in the test set: 729 step-values at p=10⁻² (test frequency 0.91·p), 69 at p=10⁻³ (0.86·p).

| model | CRPS skill vs clim. (%, ↑) | 16-step energy vs clim. (%, ↓) | size ρ (↑) | size ratio (1 = right) | tail calib. p=10⁻² (1 = right) | tail calib. p=10⁻³ |
|---|---|---|---|---|---|---|
| climatology (unweighted bank) | +0.0 | +0.0 | — | 0.57 | 0.81 | 0.64 |
| t0-gamma zero-shot, ctx 64 | +78.2 | -73.7† | 0.97 | 1.05 | 1.03 | 1.12 |
| t0-gamma zero-shot, ctx 1024 | +78.7 | -74.6† | 0.95 | 0.89 | 0.96 | 1.00 |
| contrastive MLP, Student-t, one-way | +73.3 | -69.9 | 0.97 | 0.68 | 0.98 | 0.64 |
| contrastive MLP, Student-t, one-way + bank energy | +75.6 | -72.2 | 0.97 | 0.60 | 0.86 | 0.43 |
| contrastive MLP, L2, joint | +76.0 | -72.5 | 0.97 | 0.74 | 1.02 | 0.74 |
| contrastive linear, log-quadratic, one-way | +47.3 | -45.6 | 0.72 | 1.38 | 1.98 | 1.94 |

† t0 has no joint paths; its energy score uses the Schaake shuffle (rank dependence of random bank futures). Independent / comonotone steps: ctx 64: -71.3 / -73.7, ctx 1024: -72.8 / -74.6.

**t0 as a frozen past encoder** (Student-t kernel, one-way loss; Peachtree Creek 15-min discharge)

| model | CRPS skill vs clim. (%, ↑) | 16-step energy vs clim. (%, ↓) | size ρ (↑) | size ratio (1 = right) | tail calib. p=10⁻² (1 = right) | tail calib. p=10⁻³ |
|---|---|---|---|---|---|---|
| raw past (control), KL | +74.3 | -70.9 | 0.97 | 0.63 | 0.91 | 0.56 |
| t0 embedding, ctx 64 (a), KL | — | — | — | — | — | — |
| t0 emb. + scale, ctx 64 (b), KL | — | — | — | — | — | — |
| t0 embedding, ctx 1024 (a), KL | — | — | — | — | — | — |
| t0 emb. + scale, ctx 1024 (b), KL | — | — | — | — | — | — |
| raw past (control), KL + bank energy | — | — | — | — | — | — |
| t0 embedding, ctx 64 (a), KL + bank energy | — | — | — | — | — | — |
| t0 emb. + scale, ctx 64 (b), KL + bank energy | — | — | — | — | — | — |
| t0 embedding, ctx 1024 (a), KL + bank energy | — | — | — | — | — | — |
| t0 emb. + scale, ctx 1024 (b), KL + bank energy | — | — | — | — | — | — |

### Jena 10-min rain, post-release (2026-10..2026-12)

Test windows: 2209 (2026-10-01 .. 2026-12-01); exceedances in the test set: 248 step-values at p=10⁻² (test frequency 0.70·p), 12 at p=10⁻³ (0.34·p).

| model | CRPS skill vs clim. (%, ↑) | 16-step energy vs clim. (%, ↓) | size ρ (↑) | size ratio (1 = right) | tail calib. p=10⁻² (1 = right) | tail calib. p=10⁻³ |
|---|---|---|---|---|---|---|
| climatology (unweighted bank) | +0.0 | +0.0 | — | 3.64 | 1.16 | 2.66 |
| t0-gamma zero-shot, ctx 64 | -12.9 | +33.8† | 0.40 | 53.28 | 3.31 | 11.13 |
| t0-gamma zero-shot, ctx 1024 | +2.2 | +6.6† | 0.32 | 4.77 | 3.12 | 5.18 |
| contrastive MLP, Student-t, one-way | +13.3 | -11.3 | 0.31 | 1.26 | 0.78 | 0.95 |
| contrastive MLP, Student-t, one-way + bank energy | +11.8 | -11.2 | 0.37 | 1.63 | 1.15 | 1.34 |
| contrastive MLP, L2, joint | +16.3 | -15.7 | 0.34 | 0.83 | 0.68 | 0.57 |
| contrastive linear, log-quadratic, one-way | +14.6 | -14.8 | 0.42 | 2.47 | 1.13 | 1.96 |

† t0 has no joint paths; its energy score uses the Schaake shuffle (rank dependence of random bank futures). Independent / comonotone steps: ctx 64: +61.4 / +4.0, ctx 1024: +22.1 / -5.8.

**t0 as a frozen past encoder** (Student-t kernel, one-way loss; Jena 10-min rain, post-release (2026-10..2026-12))

| model | CRPS skill vs clim. (%, ↑) | 16-step energy vs clim. (%, ↓) | size ρ (↑) | size ratio (1 = right) | tail calib. p=10⁻² (1 = right) | tail calib. p=10⁻³ |
|---|---|---|---|---|---|---|
| raw past (control), KL | -3.4 | +4.4 | 0.26 | 0.80 | 0.71 | 0.48 |
| t0 embedding, ctx 64 (a), KL | -9.7 | +8.2 | 0.16 | 2.08 | 1.34 | 1.26 |
| t0 emb. + scale, ctx 64 (b), KL | -16.6 | +12.9 | 0.15 | 2.66 | 1.57 | 1.88 |
| t0 embedding, ctx 1024 (a), KL | — | — | — | — | — | — |
| t0 emb. + scale, ctx 1024 (b), KL | — | — | — | — | — | — |
| raw past (control), KL + bank energy | +8.6 | -8.5 | 0.28 | 0.66 | 0.60 | 0.42 |
| t0 embedding, ctx 64 (a), KL + bank energy | +8.6 | -8.1 | 0.17 | 1.50 | 1.07 | 0.99 |
| t0 emb. + scale, ctx 64 (b), KL + bank energy | +6.7 | -5.9 | 0.07 | 1.96 | 1.04 | 1.55 |
| t0 embedding, ctx 1024 (a), KL + bank energy | — | — | — | — | — | — |
| t0 emb. + scale, ctx 1024 (b), KL + bank energy | — | — | — | — | — | — |

### Linear probe of the future's size

| data | test set | feature set | R² of log size | size ρ |
|---|---|---|---|---|
| btc | btc | past_ms | +0.566 | 0.772 |
| btc | btc | raw | +0.494 | 0.706 |
| btc | btc | t0a_c64 | -0.217 | 0.296 |
| btc | btc | t0b_c64 | +0.598 | 0.793 |
| rain | rain | past_ms | +0.094 | 0.383 |
| rain | rain | raw | +0.202 | 0.374 |
| rain | rain | t0a_c64 | +0.261 | 0.430 |
| rain | rain | t0b_c64 | +0.262 | 0.430 |
| rain | rain_fresh | past_ms | +0.152 | 0.414 |
| rain | rain_fresh | raw | +0.301 | 0.402 |
| rain | rain_fresh | t0a_c64 | +0.375 | 0.454 |
| rain | rain_fresh | t0b_c64 | +0.376 | 0.454 |
| flow | flow | past_ms | +0.691 | 0.925 |
| flow | flow | raw | +0.438 | 0.960 |

### Power-law tail fix (variant chosen on bank-period validation; % change vs t0 as shipped, 95% block-bootstrap CI)

| data | ctx | chosen | test set | CRPS | pinball q0.999 | exceedance log loss p=10⁻² | p=10⁻³ |
|---|---|---|---|---|---|---|---|
| btc | 64 | gpd90 | btc | -0.2 [-0.2, -0.2] | -9.2 [-13.4, -4.3] | -6.8 [-9.6, -4.2] | -18.9 [-27.8, -7.4] |
| btc | 1024 | gpd95 | btc | -0.0 [-0.0, -0.0] | -2.8 [-8.0, +2.8] | -1.4 [-5.5, +2.8] | -3.3 [-17.6, +30.2] |
| rain | 64 | gpd95 | rain | -2.4 [-3.2, -1.7] | -41.2 [-48.6, -32.6] | -14.1 [-20.9, -6.7] | -13.1 [-21.0, -4.7] |
| rain | 64 | gpd95 | rain_fresh | -1.1 [-2.7, +1.8] | -33.8 [-56.2, +36.8] | -11.0 [-27.2, +43.5] | +9.6 [-8.5, +65.3] |
| rain | 1024 | gpd99 | rain | -0.1 [-0.1, -0.1] | -22.4 [-29.0, -14.3] | -13.6 [-18.1, -9.2] | -10.6 [-16.4, -0.4] |
| rain | 1024 | gpd99 | rain_fresh | -0.1 [-0.2, +0.1] | -32.4 [-52.9, +36.5] | -16.1 [-24.2, +3.7] | +1.6 [-12.0, +63.0] |
| flow | 64 | shipped | flow | 0 (unchanged) | 0 (unchanged) | 0 (unchanged) | 0 (unchanged) |
| flow | 1024 | shipped | flow | 0 (unchanged) | 0 (unchanged) | 0 (unchanged) | 0 (unchanged) |

Fitted GPD shape xi of the upper tail (all fit windows; xi > 0 is a power law with tail index 1/xi):

| data | ctx | gpd99 | gpd95 | gpd90 |
|---|---|---|---|---|
| btc | 64 | 0.29 | 0.22 | 0.20 |
| btc | 1024 | 0.30 | 0.26 | 0.20 |
| rain | 64 | 0.32 | 0.36 | 0.35 |
| rain | 1024 | 0.47 | 0.35 | 0.31 |
| flow | 64 | 1.28 | 1.58 | 1.56 |
| flow | 1024 | 1.20 | 1.53 | 1.51 |

### Calibration of t0's upper knots by size of the past (share of outcomes above q0.95 / q0.99; nominal 5% / 1%)

| data | ctx | dry past | small past | mid past | large past |
|---|---|---|---|---|---|
| btc | 64 | — | 5.5% / 1.41% (n=1667) | 4.5% / 1.18% (n=1666) | 3.5% / 0.75% (n=1667) |
| btc | 1024 | — | 5.6% / 1.39% (n=1667) | 4.8% / 1.23% (n=1666) | 4.3% / 0.91% (n=1667) |
| rain | 64 | 1.2% / 1.21% (n=3590) | 2.8% / 0.37% (n=478) | 2.5% / 0.68% (n=462) | 1.0% / 0.07% (n=470) |
| rain | 1024 | 1.2% / 0.79% (n=3590) | 3.0% / 0.84% (n=478) | 3.3% / 0.87% (n=462) | 2.0% / 0.27% (n=470) |
| flow | 64 | — | 6.8% / 1.96% (n=1667) | 6.5% / 2.37% (n=1666) | 5.5% / 2.68% (n=1667) |
| flow | 1024 | — | 5.1% / 1.37% (n=1667) | 4.5% / 1.14% (n=1666) | 5.4% / 1.93% (n=1667) |
| rain_fresh | 64 | 1.1% / 1.15% (n=1681) | 0.7% / 0.07% (n=178) | 2.9% / 0.72% (n=174) | 1.7% / 0.50% (n=176) |
| rain_fresh | 1024 | 1.1% / 0.87% (n=1681) | 0.5% / 0.18% (n=178) | 4.6% / 1.33% (n=174) | 1.6% / 0.25% (n=176) |
