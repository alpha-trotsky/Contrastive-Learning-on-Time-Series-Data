"""GARCH(1,1) baselines on the BTC windows of the tail sweep, scored exactly like
analysis/tail_sweep.py (fair energy score of M forecast samples of the 16-step
future, relative to climatology = uniform draws from the bank period).

    python -m analysis.garch_baseline            (from test_bed/)

Fit:   GARCH(1,1), zero mean, Student-t innovations, maximum likelihood on the
       1-minute returns of the TRAINING period only (in v units).  Parameters are
       then frozen: no refitting on the bank or test period.
Models (all forecast the 16 future returns after a test past):
  clim         uniform draws from bank-period futures (the sweep's reference)
  garch64_t    sigma filtered over the 64-minute past only (started at the
               unconditional variance), then 16-step paths simulated with t shocks
  garchfull_t  sigma filtered over the whole history up to the forecast time
  garchfull_fhs  same, shocks bootstrapped from standardized TRAINING residuals
  bank_rescaled  bank futures, each multiplied by sigma(now) / sigma(at that
               future's own start): re-scaled historical simulation
Evaluated on (a) the sweep's 500 test pasts (seed 0, same selection) and
(b) every test window.
"""
import json
import math
import time

import numpy as np
import torch
from arch import arch_model
from scipy.signal import lfilter

from modalities.heavy_real import load, load_series, DEFAULTS
from evaluation.scoring import energy_score

P, F, M = 64, 16, 300


def garch_s2(x, om, al, be):
    """Conditional variances of a zero-mean GARCH(1,1), started at the sample variance."""
    s2 = np.empty(len(x))
    s2[0] = x.var()
    s2[1:] = lfilter([al], [1, -be], x[:-1] ** 2, zi=[be * (s2[0] - om / (1 - be))])[0] + om / (1 - be)
    return s2


def fit_garch_t(x):
    """MLE of zero-mean GARCH(1,1) with standardized Student-t shocks -> (omega, alpha, beta, nu)."""
    from scipy.optimize import minimize
    from scipy.special import gammaln

    def unpack(th):
        om = math.exp(th[0])
        e1, e2 = math.exp(th[1]), math.exp(th[2])
        al, be = e1 / (1 + e1 + e2), e2 / (1 + e1 + e2)     # alpha, beta > 0, alpha + beta < 1
        nu = 2.05 + math.exp(th[3])
        return om, al, be, nu

    def nll(th):
        om, al, be, nu = unpack(th)
        s2 = garch_s2(x, om, al, be)
        c = gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * math.log(math.pi * (nu - 2))
        return -(c - 0.5 * np.log(s2) - (nu + 1) / 2 * np.log1p(x ** 2 / (s2 * (nu - 2)))).mean()

    best = None
    for a0, b0 in [(0.05, 0.9), (0.15, 0.8), (0.03, 0.96)]:
        th0 = [math.log(x.var() * (1 - a0 - b0)), math.log(a0 / (1 - a0 - b0)), math.log(b0 / (1 - a0 - b0)), math.log(3.0)]
        r = minimize(nll, th0, method='Nelder-Mead', options=dict(maxiter=4000, xatol=1e-6, fatol=1e-10))
        if best is None or r.fun < best.fun:
            best = r
    return unpack(best.x)


def es_chunked(samples_fn, y, chunk=500):
    out = []
    for s in range(0, len(y), chunk):
        out.append(energy_score(samples_fn(s, min(s + chunk, len(y))), y[s:s + chunk]))
    return torch.cat(out)


def main():
    t0 = time.time()
    d = load('btc', **DEFAULTS['btc'])
    s = load_series('btc')
    r = s['x'][:, 0] / d['v_scale']                       # returns in v units, whole cleaned series
    T = len(r)
    b1 = int(0.5 * T)

    # ---- fit on the training period
    # arch's optimizer stalls at its starting values on 1.6M points (total log-likelihood
    # ~1e6), so maximise the MEAN log-likelihood directly; checked against arch on a subset.
    x_sub = r[b1 - 300000:b1]
    ref = arch_model(x_sub, mean='Zero', vol='GARCH', p=1, q=1, dist='t', rescale=False).fit(disp='off')
    mine = fit_garch_t(x_sub)
    print('check vs arch on 300k:', np.round(ref.params.values, 4), np.round(mine, 4), flush=True)
    om, al, be, nu = fit_garch_t(r[:b1])
    print(f'fit {time.time()-t0:.0f}s  omega={om:.4g} alpha={al:.4f} beta={be:.4f} nu={nu:.2f} '
          f'persistence={al+be:.6f}', flush=True)
    # start of every filter: the training-period variance (= 1 in v units).  The fitted
    # alpha + beta is ~1 (integrated GARCH), so the unconditional variance does not exist.
    s2_unc = float((r[:b1] ** 2).mean())

    # ---- filter over the full series: s2[t] = Var(r_t | r_<t)
    r2 = r ** 2
    s2 = np.empty(T)
    s2[0] = s2_unc
    c = om / (1 - be)                                     # s2 - c follows y_t = al r2_{t-1} + be y_{t-1}
    s2[1:] = lfilter([al], [1, -be], r2[:-1], zi=[be * (s2_unc - c)])[0] + c
    chk = s2_unc
    for t in range(1, 2000):
        chk = om + al * r2[t - 1] + be * chk
    assert abs(chk - s2[1999]) < 1e-9 * chk
    z_train = r[:b1] / np.sqrt(s2[:b1])                   # standardized training residuals (FHS pool)
    z_train = torch.as_tensor(z_train[np.isfinite(z_train)])

    pos = lambda ts: np.searchsorted(s['time'], ts.numpy())   # position of the first future step
    g = torch.Generator().manual_seed(0)
    te500 = torch.randperm(d['u_test'].shape[0], generator=g)[:500]
    v_bank = d['v_bank']
    p_bank = pos(d['t_bank'])
    p_test = pos(d['t_test'])
    assert np.allclose(r[p_test[:, None] + np.arange(F)], d['v_test'].numpy())
    sig_bank = torch.as_tensor(np.sqrt(s2[p_bank]))

    def s2_64(p):                                         # filter over the 64-step past only
        v = np.full(len(p), s2_unc)                     # started at the training variance
        for k in range(P, 0, -1):
            v = om + al * r2[p - k] + be * v
        return v

    t_scale = math.sqrt((nu - 2) / nu)

    def simulate(s2_start, gen, shocks):
        n = len(s2_start)
        v = torch.as_tensor(s2_start)[:, None].expand(n, M).clone()
        out = torch.empty(n, M, F, dtype=torch.float64)
        for h in range(F):
            if shocks == 't':
                z = torch.distributions.StudentT(nu).sample((n, M)).double() * t_scale
            else:
                z = z_train[torch.randint(0, len(z_train), (n, M), generator=gen)]
            out[:, :, h] = v.sqrt() * z
            v = om + al * out[:, :, h] ** 2 + be * v
        return out

    def evaluate(idx, label):
        idx = torch.as_tensor(idx)
        y = d['v_test'][idx]
        p = p_test[idx.numpy()]
        torch.manual_seed(1)
        gen = torch.Generator().manual_seed(2)
        s2_full, s2_short = s2[p], s2_64(p)
        models = {
            'clim': lambda a, b: v_bank[torch.randint(0, len(v_bank), (b - a, M), generator=gen)],
            'garch64_t': lambda a, b: simulate(s2_short[a:b], gen, 't'),
            'garchfull_t': lambda a, b: simulate(s2_full[a:b], gen, 't'),
            'garchfull_fhs': lambda a, b: simulate(s2_full[a:b], gen, 'fhs'),
            'bank_rescaled': lambda a, b: (lambda j: v_bank[j] * (torch.as_tensor(np.sqrt(s2_full[a:b]))[:, None]
                                                                  / sig_bank[j])[..., None])(
                torch.randint(0, len(v_bank), (b - a, M), generator=gen)),
        }
        scores = {k: es_chunked(f, y) for k, f in models.items()}
        # a second, independent climatology draw: the noise floor of the reference itself
        scores['clim_redraw'] = es_chunked(models['clim'], y)
        ref = scores['clim']
        out = {}
        for k, sc in scores.items():
            diff = (sc - ref).numpy()
            n = len(diff)
            # Newey-West SE (windows overlap in time when all test windows are used)
            L = 0 if n <= 1000 else 20
            dc = diff - diff.mean()
            var = dc @ dc / n + 2 * sum((1 - l / (L + 1)) * (dc[l:] @ dc[:-l]) / n for l in range(1, L + 1))
            se = math.sqrt(var / n)
            out[k] = {'excess_pct': 100 * diff.mean() / ref.mean().item(),
                      'se_pct': 100 * se / ref.mean().item(),
                      'dm_t': diff.mean() / se if se > 0 else 0.0}
            print(f'{label:>5}  {k:<14} {out[k]["excess_pct"]:+7.2f}%  +- {out[k]["se_pct"]:.2f}  (DM t = {out[k]["dm_t"]:+.1f})',
                  flush=True)
        return out

    results = {'params': dict(omega=om, alpha=al, beta=be, nu=nu),
               'sweep500': evaluate(te500, 'n=500'),
               'all_test': evaluate(np.arange(len(p_test)), f'n={len(p_test)}')}
    json.dump(results, open('results/tail_sweep/btc_garch_baselines.json', 'w'), indent=1)
    print(f'total {time.time()-t0:.0f}s')


if __name__ == '__main__':
    main()
