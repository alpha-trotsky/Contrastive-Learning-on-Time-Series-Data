
### BTC/USDT 1-min returns

Test windows: 5000 (2023-10-21 .. 2024-12-31); exceedances in the test set: 236 step-values at p=10⁻² (test frequency 0.29·p), 12 at p=10⁻³ (0.15·p).

| model | CRPS skill vs clim. (%, ↑) | 16-step energy vs clim. (%, ↓) | size ρ (↑) | size ratio (1 = right) | tail calib. p=10⁻² (1 = right) | tail calib. p=10⁻³ |
|---|---|---|---|---|---|---|
| climatology (unweighted bank) | +0.0 | +0.0 | — | 1.18 | 1.72 | 2.80 |
| t0-gamma zero-shot, ctx 64 | +1.3 | -1.0† | 0.77 | 2.10 | 2.65 | 6.00 |
| t0-gamma zero-shot, ctx 1024 | — | — | — | — | — | — |
| contrastive MLP, Student-t, one-way | — | — | — | — | — | — |
| contrastive MLP, Student-t, one-way + bank energy | — | — | — | — | — | — |
| contrastive MLP, L2, joint | — | — | — | — | — | — |
| contrastive linear, log-quadratic, one-way | — | — | — | — | — | — |

† t0 has no joint paths; its energy score uses the Schaake shuffle (rank dependence of random bank futures). Independent / comonotone steps: ctx 64: +0.2 / +7.6.

**t0 as a frozen past encoder** (Student-t kernel, one-way loss; BTC/USDT 1-min returns)

| model | CRPS skill vs clim. (%, ↑) | 16-step energy vs clim. (%, ↓) | size ρ (↑) | size ratio (1 = right) | tail calib. p=10⁻² (1 = right) | tail calib. p=10⁻³ |
|---|---|---|---|---|---|---|
| raw past (control), KL | — | — | — | — | — | — |
| t0 embedding, ctx 64 (a), KL | — | — | — | — | — | — |
| t0 emb. + scale, ctx 64 (b), KL | — | — | — | — | — | — |
| t0 embedding, ctx 1024 (a), KL | — | — | — | — | — | — |
| t0 emb. + scale, ctx 1024 (b), KL | — | — | — | — | — | — |
| raw past (control), KL + bank energy | — | — | — | — | — | — |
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
| contrastive MLP, Student-t, one-way + bank energy | — | — | — | — | — | — |
| contrastive MLP, L2, joint | — | — | — | — | — | — |
| contrastive linear, log-quadratic, one-way | — | — | — | — | — | — |

† t0 has no joint paths; its energy score uses the Schaake shuffle (rank dependence of random bank futures). Independent / comonotone steps: ctx 64: +64.3 / +2.0, ctx 1024: +21.5 / -5.5.

**t0 as a frozen past encoder** (Student-t kernel, one-way loss; Jena 10-min rain (2021-07..2025-12))

| model | CRPS skill vs clim. (%, ↑) | 16-step energy vs clim. (%, ↓) | size ρ (↑) | size ratio (1 = right) | tail calib. p=10⁻² (1 = right) | tail calib. p=10⁻³ |
|---|---|---|---|---|---|---|
| raw past (control), KL | — | — | — | — | — | — |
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
| t0-gamma zero-shot, ctx 1024 | — | — | — | — | — | — |
| contrastive MLP, Student-t, one-way | +13.3 | -11.3 | 0.31 | 1.26 | 0.78 | 0.95 |
| contrastive MLP, Student-t, one-way + bank energy | — | — | — | — | — | — |
| contrastive MLP, L2, joint | — | — | — | — | — | — |
| contrastive linear, log-quadratic, one-way | — | — | — | — | — | — |

† t0 has no joint paths; its energy score uses the Schaake shuffle (rank dependence of random bank futures). Independent / comonotone steps: ctx 64: +61.4 / +4.0.

**t0 as a frozen past encoder** (Student-t kernel, one-way loss; Jena 10-min rain, post-release (2026-10..2026-12))

| model | CRPS skill vs clim. (%, ↑) | 16-step energy vs clim. (%, ↓) | size ρ (↑) | size ratio (1 = right) | tail calib. p=10⁻² (1 = right) | tail calib. p=10⁻³ |
|---|---|---|---|---|---|---|
| raw past (control), KL | — | — | — | — | — | — |
| t0 embedding, ctx 64 (a), KL | — | — | — | — | — | — |
| t0 emb. + scale, ctx 64 (b), KL | — | — | — | — | — | — |
| t0 embedding, ctx 1024 (a), KL | — | — | — | — | — | — |
| t0 emb. + scale, ctx 1024 (b), KL | — | — | — | — | — | — |
| raw past (control), KL + bank energy | — | — | — | — | — | — |
| t0 embedding, ctx 64 (a), KL + bank energy | — | — | — | — | — | — |
| t0 emb. + scale, ctx 64 (b), KL + bank energy | — | — | — | — | — | — |
| t0 embedding, ctx 1024 (a), KL + bank energy | — | — | — | — | — | — |
| t0 emb. + scale, ctx 1024 (b), KL + bank energy | — | — | — | — | — | — |

### Linear probe of the future's size

| data | test set | feature set | R² of log size | size ρ |
|---|---|---|---|---|
