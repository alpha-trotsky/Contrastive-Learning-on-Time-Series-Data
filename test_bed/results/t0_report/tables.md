
### BTC/USDT 1-min returns

Test windows: 5000 (2023-10-21 .. 2024-12-31); exceedances in the test set: 236 step-values at p=10⁻² (test frequency 0.29·p), 12 at p=10⁻³ (0.15·p).

| model | CRPS skill vs clim. (%, ↑) | 16-step energy vs clim. (%, ↓) | size ρ (↑) | size ratio (1 = right) | tail calib. p=10⁻² (1 = right) | tail calib. p=10⁻³ |
|---|---|---|---|---|---|---|
| climatology (unweighted bank) | +0.0 | +0.0 | — | 1.18 | 1.72 | 2.80 |
| t0-gamma zero-shot, ctx 64 | +1.3 | -1.0† | 0.77 | 2.10 | 2.65 | 6.00 |
| t0-gamma zero-shot, ctx 1024 | +4.0 | -3.6† | 0.78 | 1.21 | 1.42 | 2.33 |
| contrastive MLP, Student-t, one-way | +3.5 ± 0.1 | -3.3 ± 0.1 | 0.75 ± 0.01 | 1.05 ± 0.03 | 1.34 ± 0.08 | 1.78 ± 0.19 |
| contrastive MLP, Student-t, one-way + bank energy | +3.4 ± 0.1 | -3.2 ± 0.1 | 0.77 ± 0.00 | 0.96 ± 0.02 | 1.13 ± 0.04 | 1.05 ± 0.01 |
| contrastive MLP, L2, joint | +4.0 ± 0.1 | -3.8 ± 0.1 | 0.78 ± 0.01 | 1.08 ± 0.07 | 1.54 ± 0.13 | 2.26 ± 0.22 |
| contrastive linear, log-quadratic, one-way | +4.2 ± 0.0 | -4.0 ± 0.0 | 0.79 ± 0.00 | 0.96 ± 0.00 | 1.08 ± 0.00 | 1.33 ± 0.01 |

† t0 has no joint paths; its energy score uses the Schaake shuffle (rank dependence of random bank futures). Independent / comonotone steps: ctx 64: +0.2 / +7.6, ctx 1024: -3.5 / +5.6.

**t0 as a frozen past encoder** (Student-t kernel, one-way loss; BTC/USDT 1-min returns)

| model | CRPS skill vs clim. (%, ↑) | 16-step energy vs clim. (%, ↓) | size ρ (↑) | size ratio (1 = right) | tail calib. p=10⁻² (1 = right) | tail calib. p=10⁻³ |
|---|---|---|---|---|---|---|
| raw past (control), KL | -21.4 ± 1.6 | +23.1 ± 2.0 | 0.64 ± 0.01 | 1.27 ± 0.11 | 2.18 ± 0.25 | 2.16 ± 0.68 |
| t0 embedding, ctx 64 (a), KL | -43.1 ± 2.2 | +45.5 ± 2.4 | 0.18 ± 0.02 | 2.02 ± 0.13 | 3.94 ± 0.33 | 4.20 ± 0.40 |
| t0 emb. + scale, ctx 64 (b), KL | -22.5 ± 0.1 | +23.9 ± 0.0 | 0.67 ± 0.01 | 1.22 ± 0.03 | 1.89 ± 0.05 | 1.91 ± 0.33 |
| t0 embedding, ctx 1024 (a), KL | -42.2 ± 2.2 | +44.0 ± 2.4 | 0.50 ± 0.02 | 2.07 ± 0.09 | 4.29 ± 0.55 | 4.67 ± 0.89 |
| t0 emb. + scale, ctx 1024 (b), KL | -22.7 ± 0.0 | +23.8 ± 0.0 | 0.70 ± 0.00 | 1.12 ± 0.01 | 1.70 ± 0.08 | 1.75 ± 0.15 |
| raw past (control), KL + bank energy | -3.1 ± 0.2 | +3.9 ± 0.2 | 0.63 ± 0.01 | 0.97 ± 0.02 | 1.12 ± 0.00 | 0.84 ± 0.12 |
| t0 embedding, ctx 64 (a), KL + bank energy | -13.6 ± 0.1 | +15.3 ± 0.1 | 0.16 ± 0.02 | 1.51 ± 0.02 | 2.23 ± 0.12 | 1.65 ± 0.22 |
| t0 emb. + scale, ctx 64 (b), KL + bank energy | -4.9 ± 0.0 | +5.8 ± 0.1 | 0.67 ± 0.01 | 0.96 ± 0.01 | 1.00 ± 0.03 | 0.56 ± 0.13 |
| t0 embedding, ctx 1024 (a), KL + bank energy | -11.4 ± 0.6 | +13.1 ± 0.8 | 0.50 ± 0.03 | 1.57 ± 0.14 | 2.36 ± 0.43 | 1.58 ± 0.36 |
| t0 emb. + scale, ctx 1024 (b), KL + bank energy | -5.6 ± 0.3 | +6.4 ± 0.3 | 0.69 ± 0.01 | 0.90 ± 0.02 | 0.83 ± 0.04 | 0.51 ± 0.11 |

### Jena 10-min rain (2021-07..2025-12)

Test windows: 5000 (2021-08-02 .. 2026-01-01); exceedances in the test set: 766 step-values at p=10⁻² (test frequency 0.96·p), 75 at p=10⁻³ (0.94·p).

| model | CRPS skill vs clim. (%, ↑) | 16-step energy vs clim. (%, ↓) | size ρ (↑) | size ratio (1 = right) | tail calib. p=10⁻² (1 = right) | tail calib. p=10⁻³ |
|---|---|---|---|---|---|---|
| climatology (unweighted bank) | +0.0 | +0.0 | — | 1.06 | 0.85 | 0.96 |
| t0-gamma zero-shot, ctx 64 | -10.9 | +31.7† | 0.38 | 46.73 | 2.61 | 5.47 |
| t0-gamma zero-shot, ctx 1024 | +4.4 | +4.3† | 0.31 | 6.42 | 2.40 | 3.53 |
| contrastive MLP, Student-t, one-way | +8.1 ± 0.4 | -6.9 ± 0.1 | 0.30 ± 0.03 | 0.61 ± 0.05 | 0.79 ± 0.03 | 0.61 ± 0.06 |
| contrastive MLP, Student-t, one-way + bank energy | +8.7 ± 0.8 | -8.1 ± 1.1 | 0.35 ± 0.00 | 0.53 ± 0.09 | 0.87 ± 0.14 | 0.58 ± 0.11 |
| contrastive MLP, L2, joint | +10.1 ± 0.4 | -9.4 ± 0.7 | 0.36 ± 0.02 | 0.62 ± 0.44 | 0.70 ± 0.21 | 0.55 ± 0.34 |
| contrastive linear, log-quadratic, one-way | +9.7 ± 0.0 | -8.7 ± 0.1 | 0.40 ± 0.00 | 1.04 ± 0.00 | 0.93 ± 0.01 | 0.96 ± 0.01 |

† t0 has no joint paths; its energy score uses the Schaake shuffle (rank dependence of random bank futures). Independent / comonotone steps: ctx 64: +64.3 / +2.0, ctx 1024: +21.5 / -5.5.

**t0 as a frozen past encoder** (Student-t kernel, one-way loss; Jena 10-min rain (2021-07..2025-12))

| model | CRPS skill vs clim. (%, ↑) | 16-step energy vs clim. (%, ↓) | size ρ (↑) | size ratio (1 = right) | tail calib. p=10⁻² (1 = right) | tail calib. p=10⁻³ |
|---|---|---|---|---|---|---|
| raw past (control), KL | -8.1 ± 1.2 | +8.6 ± 1.3 | 0.26 ± 0.00 | 0.64 ± 0.02 | 0.80 ± 0.00 | 0.60 ± 0.03 |
| t0 embedding, ctx 64 (a), KL | -13.4 ± 0.5 | +12.9 ± 0.2 | 0.12 ± 0.04 | 0.71 ± 0.07 | 1.04 ± 0.02 | 0.78 ± 0.03 |
| t0 emb. + scale, ctx 64 (b), KL | -12.8 ± 7.1 | +12.1 ± 3.8 | 0.05 ± 0.01 | 0.79 ± 0.14 | 0.96 ± 0.25 | 0.86 ± 0.22 |
| t0 embedding, ctx 1024 (a), KL | -19.1 ± 8.6 | +21.3 ± 7.4 | 0.17 ± 0.00 | 0.78 ± 0.14 | 0.84 ± 0.11 | 0.79 ± 0.07 |
| t0 emb. + scale, ctx 1024 (b), KL | -28.4 ± 4.2 | +33.0 ± 5.0 | 0.14 ± 0.02 | 1.13 ± 0.31 | 1.08 ± 0.04 | 1.32 ± 0.40 |
| raw past (control), KL + bank energy | +4.1 ± 1.2 | -3.2 ± 1.1 | 0.24 ± 0.03 | 0.44 ± 0.07 | 0.67 ± 0.05 | 0.46 ± 0.12 |
| t0 embedding, ctx 64 (a), KL + bank energy | +4.6 ± 0.6 | -3.8 ± 0.1 | 0.11 ± 0.07 | 0.51 ± 0.06 | 0.77 ± 0.03 | 0.46 ± 0.05 |
| t0 emb. + scale, ctx 64 (b), KL + bank energy | +5.3 ± 0.6 | -4.1 ± 0.6 | 0.13 ± 0.01 | 0.67 ± 0.11 | 0.92 ± 0.09 | 0.70 ± 0.14 |
| t0 embedding, ctx 1024 (a), KL + bank energy | +0.0 ± 0.5 | +1.5 ± 0.3 | 0.05 ± 0.02 | 0.43 ± 0.05 | 0.79 ± 0.08 | 0.40 ± 0.04 |
| t0 emb. + scale, ctx 1024 (b), KL + bank energy | +0.5 ± 0.8 | +1.4 ± 0.2 | 0.04 ± 0.01 | 0.41 ± 0.01 | 0.74 ± 0.00 | 0.39 ± 0.02 |

### Peachtree Creek 15-min discharge

Test windows: 5000 (2018-05-07 .. 2026-01-01); exceedances in the test set: 729 step-values at p=10⁻² (test frequency 0.91·p), 69 at p=10⁻³ (0.86·p).

| model | CRPS skill vs clim. (%, ↑) | 16-step energy vs clim. (%, ↓) | size ρ (↑) | size ratio (1 = right) | tail calib. p=10⁻² (1 = right) | tail calib. p=10⁻³ |
|---|---|---|---|---|---|---|
| climatology (unweighted bank) | +0.0 | +0.0 | — | 0.57 | 0.81 | 0.64 |
| t0-gamma zero-shot, ctx 64 | +78.2 | -73.7† | 0.97 | 1.05 | 1.03 | 1.12 |
| t0-gamma zero-shot, ctx 1024 | +78.7 | -74.6† | 0.95 | 0.89 | 0.96 | 1.00 |
| contrastive MLP, Student-t, one-way | +73.7 ± 0.5 | -70.3 ± 0.6 | 0.97 ± 0.00 | 0.68 ± 0.01 | 0.98 ± 0.01 | 0.67 ± 0.04 |
| contrastive MLP, Student-t, one-way + bank energy | +75.5 ± 0.1 | -72.1 ± 0.1 | 0.97 ± 0.00 | 0.60 ± 0.00 | 0.86 ± 0.00 | 0.44 ± 0.01 |
| contrastive MLP, L2, joint | +75.7 ± 0.5 | -72.2 ± 0.5 | 0.96 ± 0.01 | 0.70 ± 0.05 | 1.00 ± 0.03 | 0.67 ± 0.10 |
| contrastive linear, log-quadratic, one-way | +46.6 ± 1.1 | -44.9 ± 1.1 | 0.73 ± 0.01 | 1.42 ± 0.06 | 2.04 ± 0.09 | 2.01 ± 0.11 |

† t0 has no joint paths; its energy score uses the Schaake shuffle (rank dependence of random bank futures). Independent / comonotone steps: ctx 64: -71.3 / -73.7, ctx 1024: -72.8 / -74.6.

**t0 as a frozen past encoder** (Student-t kernel, one-way loss; Peachtree Creek 15-min discharge)

| model | CRPS skill vs clim. (%, ↑) | 16-step energy vs clim. (%, ↓) | size ρ (↑) | size ratio (1 = right) | tail calib. p=10⁻² (1 = right) | tail calib. p=10⁻³ |
|---|---|---|---|---|---|---|
| raw past (control), KL | +73.7 ± 0.9 | -70.3 ± 0.9 | 0.97 ± 0.00 | 0.67 ± 0.05 | 0.96 ± 0.07 | 0.64 ± 0.12 |
| t0 embedding, ctx 64 (a), KL | +39.7 ± 0.2 | -37.4 ± 0.1 | 0.67 ± 0.01 | 0.80 ± 0.04 | 1.06 ± 0.03 | 1.23 ± 0.26 |
| t0 emb. + scale, ctx 64 (b), KL | +68.5 ± 0.0 | -64.6 ± 0.1 | 0.85 ± 0.07 | 0.80 ± 0.02 | 1.09 ± 0.01 | 0.95 ± 0.08 |
| t0 embedding, ctx 1024 (a), KL | +39.5 ± 6.0 | -34.5 ± 7.8 | 0.72 ± 0.02 | 0.99 ± 0.05 | 1.47 ± 0.22 | 1.22 ± 0.14 |
| t0 emb. + scale, ctx 1024 (b), KL | +59.5 ± 8.4 | -54.6 ± 10.4 | 0.84 ± 0.04 | 0.93 ± 0.34 | 1.32 ± 0.41 | 1.15 ± 0.73 |
| raw past (control), KL + bank energy | +75.5 ± 0.4 | -72.1 ± 0.4 | 0.97 ± 0.01 | 0.61 ± 0.06 | 0.87 ± 0.07 | 0.52 ± 0.13 |
| t0 embedding, ctx 64 (a), KL + bank energy | +42.1 ± 0.5 | -40.3 ± 0.5 | 0.70 ± 0.01 | 0.70 ± 0.06 | 1.09 ± 0.07 | 0.58 ± 0.20 |
| t0 emb. + scale, ctx 64 (b), KL + bank energy | +71.1 ± 0.4 | -67.9 ± 0.4 | 0.94 ± 0.01 | 0.63 ± 0.02 | 0.88 ± 0.02 | 0.64 ± 0.03 |
| t0 embedding, ctx 1024 (a), KL + bank energy | +45.4 ± 1.3 | -43.4 ± 1.3 | 0.77 ± 0.00 | 0.91 ± 0.02 | 1.22 ± 0.06 | 1.38 ± 0.02 |
| t0 emb. + scale, ctx 1024 (b), KL + bank energy | +64.4 ± 0.9 | -61.3 ± 0.9 | 0.90 ± 0.01 | 0.71 ± 0.04 | 1.05 ± 0.05 | 0.73 ± 0.03 |

### Jena 10-min rain, post-release (2026-10..2026-12)

Test windows: 2209 (2026-10-01 .. 2026-12-01); exceedances in the test set: 248 step-values at p=10⁻² (test frequency 0.70·p), 12 at p=10⁻³ (0.34·p).

| model | CRPS skill vs clim. (%, ↑) | 16-step energy vs clim. (%, ↓) | size ρ (↑) | size ratio (1 = right) | tail calib. p=10⁻² (1 = right) | tail calib. p=10⁻³ |
|---|---|---|---|---|---|---|
| climatology (unweighted bank) | +0.0 | +0.0 | — | 3.64 | 1.16 | 2.66 |
| t0-gamma zero-shot, ctx 64 | -12.9 | +33.8† | 0.40 | 53.28 | 3.31 | 11.13 |
| t0-gamma zero-shot, ctx 1024 | +2.2 | +6.6† | 0.32 | 4.77 | 3.12 | 5.18 |
| contrastive MLP, Student-t, one-way | +12.3 ± 1.5 | -10.6 ± 0.9 | 0.30 ± 0.01 | 1.30 ± 0.06 | 0.77 ± 0.01 | 1.01 ± 0.07 |
| contrastive MLP, Student-t, one-way + bank energy | +11.6 ± 0.2 | -11.3 ± 0.2 | 0.36 ± 0.02 | 1.47 ± 0.23 | 1.03 ± 0.17 | 1.22 ± 0.18 |
| contrastive MLP, L2, joint | +15.9 ± 0.5 | -15.5 ± 0.4 | 0.33 ± 0.02 | 1.64 ± 1.16 | 0.87 ± 0.26 | 1.05 ± 0.68 |
| contrastive linear, log-quadratic, one-way | +14.5 ± 0.1 | -14.7 ± 0.1 | 0.41 ± 0.01 | 2.47 ± 0.00 | 1.13 ± 0.00 | 1.96 ± 0.00 |

† t0 has no joint paths; its energy score uses the Schaake shuffle (rank dependence of random bank futures). Independent / comonotone steps: ctx 64: +61.4 / +4.0, ctx 1024: +22.1 / -5.8.

**t0 as a frozen past encoder** (Student-t kernel, one-way loss; Jena 10-min rain, post-release (2026-10..2026-12))

| model | CRPS skill vs clim. (%, ↑) | 16-step energy vs clim. (%, ↓) | size ρ (↑) | size ratio (1 = right) | tail calib. p=10⁻² (1 = right) | tail calib. p=10⁻³ |
|---|---|---|---|---|---|---|
| raw past (control), KL | -4.8 ± 2.0 | +6.3 ± 2.6 | 0.28 ± 0.03 | 1.16 ± 0.51 | 0.84 ± 0.19 | 0.86 ± 0.53 |
| t0 embedding, ctx 64 (a), KL | -12.4 ± 3.8 | +13.7 ± 7.7 | 0.19 ± 0.04 | 2.23 ± 0.21 | 1.36 ± 0.03 | 1.75 ± 0.69 |
| t0 emb. + scale, ctx 64 (b), KL | -11.3 ± 7.5 | +10.3 ± 3.6 | 0.13 ± 0.03 | 2.23 ± 0.61 | 1.25 ± 0.46 | 1.72 ± 0.23 |
| t0 embedding, ctx 1024 (a), KL | -12.5 ± 3.4 | +12.2 ± 1.9 | 0.20 ± 0.03 | 1.44 ± 0.17 | 1.05 ± 0.06 | 1.40 ± 0.36 |
| t0 emb. + scale, ctx 1024 (b), KL | -16.7 ± 2.9 | +17.8 ± 0.9 | 0.23 ± 0.03 | 1.42 ± 0.12 | 1.18 ± 0.17 | 1.16 ± 0.20 |
| raw past (control), KL + bank energy | +8.9 ± 0.5 | -8.5 ± 0.0 | 0.26 ± 0.03 | 0.70 ± 0.06 | 0.61 ± 0.02 | 0.48 ± 0.09 |
| t0 embedding, ctx 64 (a), KL + bank energy | +9.1 ± 0.7 | -8.5 ± 0.5 | 0.10 ± 0.09 | 1.62 ± 0.17 | 0.99 ± 0.11 | 1.11 ± 0.17 |
| t0 emb. + scale, ctx 64 (b), KL + bank energy | +7.5 ± 1.1 | -6.6 ± 1.0 | 0.08 ± 0.01 | 1.83 ± 0.19 | 1.01 ± 0.04 | 1.40 ± 0.21 |
| t0 embedding, ctx 1024 (a), KL + bank energy | +6.9 ± 0.4 | -4.6 ± 0.0 | 0.13 ± 0.02 | 1.22 ± 0.02 | 0.91 ± 0.03 | 0.87 ± 0.01 |
| t0 emb. + scale, ctx 1024 (b), KL + bank energy | +7.3 ± 0.5 | -6.6 ± 0.9 | 0.16 ± 0.02 | 1.03 ± 0.16 | 0.79 ± 0.13 | 0.71 ± 0.13 |

### Linear probe of the future's size

| data | test set | feature set | R² of log size | size ρ |
|---|---|---|---|---|
| btc | btc | past_ms | +0.566 | 0.772 |
| btc | btc | raw | +0.494 | 0.706 |
| btc | btc | t0a_c64 | -0.217 | 0.296 |
| btc | btc | t0b_c64 | +0.598 | 0.793 |
| btc | btc | t0a_c1024 | -0.021 | 0.656 |
| btc | btc | t0b_c1024 | +0.630 | 0.799 |
| rain | rain | past_ms | +0.094 | 0.383 |
| rain | rain | raw | +0.202 | 0.374 |
| rain | rain | t0a_c64 | +0.261 | 0.430 |
| rain | rain | t0b_c64 | +0.262 | 0.430 |
| rain | rain | t0a_c1024 | +0.257 | 0.356 |
| rain | rain | t0b_c1024 | +0.257 | 0.356 |
| rain | rain_fresh | past_ms | +0.152 | 0.414 |
| rain | rain_fresh | raw | +0.301 | 0.402 |
| rain | rain_fresh | t0a_c64 | +0.375 | 0.454 |
| rain | rain_fresh | t0b_c64 | +0.376 | 0.454 |
| rain | rain_fresh | t0a_c1024 | +0.385 | 0.353 |
| rain | rain_fresh | t0b_c1024 | +0.385 | 0.352 |
| flow | flow | past_ms | +0.691 | 0.925 |
| flow | flow | raw | +0.438 | 0.960 |
| flow | flow | t0a_c64 | +0.730 | 0.765 |
| flow | flow | t0b_c64 | +0.783 | 0.790 |
| flow | flow | t0a_c1024 | +0.775 | 0.797 |
| flow | flow | t0b_c1024 | +0.840 | 0.864 |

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
