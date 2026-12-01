"""Power-law tail fix for t0-gamma's quantile forecasts (docs/t0_report.md).

t0 predicts 21 quantile knots (0.01, 0.05, ..., 0.95, 0.99), interpolates
linearly between them, and beyond them uses exponential tails in data space
(t0.quantile.extend_quantile_tails, after Park et al. 2111.06581):

    Q(u) = q99 + s log(0.01 / (1 - u)),   s = (q99 - q95) / log(5),   u > 0.99

(mirrored below 0.01).  The score-tails note says that on heavy-tailed data a
forecast's tail should be polynomial, not exponential.  This script replaces
t0's tail by a generalized Pareto (GPD) tail above a threshold level tau and
compares the variants on the shared test windows:

    shipped   t0 as published (rebuilt from the 21 knots; checked against the
              direct t0 run in t0_<data>_c<L>.json)
    clamp     no extrapolation: Q flat beyond q01 / q99
    gpd99     GPD beyond tau = 0.99: replaces ONLY t0's extrapolation rule
    gpd95     GPD beyond tau = 0.95: also replaces t0's 0.99 knot
    gpd90     GPD beyond tau = 0.90: also replaces the 0.95 knot
For the non-negative series (rain, flow) only the UPPER tail is replaced; the
lower tail stays t0's.

GPD tail above the threshold q_tau of each forecast (upper side; lower mirrored):

    Q(u) = q_tau + sigma / xi * [((1 - u)/(1 - tau))^(-xi) - 1],   u > tau
    sigma = kappa * (q_tau - q50) + kappa0

so the threshold, the exceedance probability 1 - tau and (through q_tau - q50)
the size of the tail all come from t0's own forecast for that window; xi > 0
is a power law with tail index 1/xi.  (xi, kappa, kappa0) are fitted by
maximum likelihood on the exceedances of 5000 BANK-period windows (never used
for testing), separately per dataset, context and side.  For rain and flow
(non-negative histories, where t0 clips at 0) every variant is clipped at 0.

Usage (from test_bed/):  python -m analysis.t0_tailfix --data btc --ctx 64
"""
import argparse
import json
import math
import time

import numpy as np
import torch

from analysis.t0_data import OUT, long_context, prepare, quantile_metrics, size_bins, summarize
from analysis.t0_zero_shot import NATIVE, climatology, levels

MIN_EXC = 50


def native_fit_quantiles(dd, ctx, threads):
    """t0's 21 knots on the bank-period fit windows (cached)."""
    f = OUT / 'native' / f"{dd['name']}_fit_c{ctx}.npz"
    if f.exists():
        return np.load(f)['q']
    torch.set_num_threads(threads)
    from t0 import T0Forecaster
    model = T0Forecaster.from_pretrained('theforecastingcompany/t0-gamma').eval()
    c = long_context(dd, dd['f_fit'], ctx)
    Q = []
    for s in range(0, c.shape[0], 128):
        out = model.predict(torch.as_tensor(c[s:s + 128], dtype=torch.float32), horizon=dd['F'],
                            quantile_levels=NATIVE, symmetric_averaging=True, clip_nonnegative=True, snap_integers=False)
        Q.append(out.quantiles.numpy())
    Q = np.concatenate(Q)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, q=Q)
    return Q


def native_test_quantiles(name, ctx):
    z = np.load(OUT / f't0_{name}_c{ctx}_quantiles.npz')
    lv = z['levels']
    idx = [int(np.argmin(np.abs(lv - q))) for q in NATIVE]
    assert np.allclose(lv[idx], NATIVE, atol=1e-6), lv
    return z['q'][..., idx]


# ---------------------------------------------------------------------------
# tails
# ---------------------------------------------------------------------------

def _side(K, y, tau, upper):
    """Threshold q_tau, reference spread (q_tau - q50 >= 0) and exceedances, per (window, step)."""
    k = NATIVE.index(round(tau if upper else 1 - tau, 2))
    q_t, q50 = K[..., k], K[..., NATIVE.index(0.5)]
    r = (q_t - q50) if upper else (q50 - q_t)
    z = (y - q_t) if upper else (q_t - y)
    return q_t, r.clamp_min(0), z


def fit_gpd(K, y, tau, upper):
    """MLE of (xi, kappa, kappa0) on exceedances z > 0 with sigma = kappa r + kappa0."""
    _, r, z = _side(K, y, tau, upper)
    m = z > 0
    n = int(m.sum())
    if n < MIN_EXC:
        return {'n_exc': n, 'ok': False}
    z, r = z[m], r[m]
    zs = z.median()                                     # work in units of the median exceedance
    z, r = z / zs, r / zs
    p = torch.tensor([0.1, math.log(0.5), math.log(0.5)], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([p], max_iter=500, line_search_fn='strong_wolfe')

    def nll():
        xi = p[0].clamp(-0.45, 3.0)
        sig = p[1].exp() * r + p[2].exp()
        t = 1 + xi * z / sig
        ll = -sig.log() - (1 / xi + 1) * torch.log(t.clamp_min(1e-12)) if abs(xi.item()) > 1e-6 else -sig.log() - z / sig
        pen = 1e6 * (t <= 0).double().sum()
        return -(ll.mean()) + pen

    def closure():
        opt.zero_grad()
        loss = nll()
        loss.backward()
        return loss
    for _ in range(3):
        opt.step(closure)
    xi = float(p[0].detach().clamp(-0.45, 3.0))
    return {'n_exc': n, 'ok': True, 'xi': xi, 'kappa': float(p[1].exp()), 'kappa0': float(p[2].exp() * zs),
            'nll': float(nll()), 'z_median': float(zs)}


def build(K, lv, variant, params=None, clip0=False):
    """Full quantile function at levels lv from the 21 knots K (n, F, 21)."""
    kn = torch.tensor(NATIVE, dtype=torch.float64)
    lv = torch.as_tensor(lv, dtype=torch.float64)
    K = K.double()
    # body: linear interpolation between knots (exactly what t0 does), flat beyond
    i = torch.searchsorted(kn, lv.clamp(kn[0], kn[-1])).clamp(1, len(kn) - 1)
    w = ((lv.clamp(kn[0], kn[-1]) - kn[i - 1]) / (kn[i] - kn[i - 1]))
    Q = K[..., i - 1] + w * (K[..., i] - K[..., i - 1])
    if variant != 'clamp':                      # t0's own exponential tails (kept where a GPD does not replace them)
        sl = ((K[..., 1] - K[..., 0]) / math.log(kn[1] / kn[0])).clamp_min(0)
        sr = ((K[..., -1] - K[..., -2]) / math.log((1 - kn[-2]) / (1 - kn[-1]))).clamp_min(0)
        lo, hi = lv < kn[0], lv > kn[-1]
        Q[..., lo] = K[..., :1] + sl[..., None] * torch.log(lv[lo] / kn[0])
        Q[..., hi] = K[..., -1:] + sr[..., None] * torch.log((1 - kn[-1]) / (1 - lv[hi]))
    if variant.startswith('gpd'):
        tau = {'gpd99': 0.99, 'gpd95': 0.95, 'gpd90': 0.90}[variant]
        # non-negative series: only the upper tail is heavy; the lower one stays t0's
        for upper in ((True,) if clip0 else (True, False)):
            pr = params['upper' if upper else 'lower']
            sel = (lv > tau) if upper else (lv < 1 - tau)
            if not pr['ok']:                    # too few exceedances: flat beyond the threshold
                q_t = K[..., NATIVE.index(round(tau if upper else 1 - tau, 2))]
                Q[..., sel] = q_t[..., None].expand(*q_t.shape, int(sel.sum()))
                continue
            q_t, r, _ = _side(K, torch.zeros_like(K[..., 0]), tau, upper)
            sig = pr['kappa'] * r + pr['kappa0']
            u = lv[sel]
            t = ((1 - u) / (1 - tau)) if upper else (u / (1 - tau))
            xi = pr['xi']
            g = (t ** (-xi) - 1) / xi if abs(xi) > 1e-6 else -torch.log(t)
            Q[..., sel] = q_t[..., None] + (1 if upper else -1) * sig[..., None] * g
    if variant not in ('shipped', 'clamp', 'gpd99', 'gpd95', 'gpd90'):
        raise ValueError(variant)
    if clip0:
        Q = Q.clamp_min(0)
    return Q


def block_bootstrap(a, b, block=50, B=2000, seed=0):
    """% change of mean(a) vs mean(b) (paired per test window, windows in time order) with a
    95% moving-block bootstrap interval (blocks of `block` consecutive windows)."""
    a, b = a.double(), b.double()
    n = a.shape[0]
    g = torch.Generator().manual_seed(seed)
    nb = math.ceil(n / block)
    starts = torch.randint(0, n - block + 1, (B, nb), generator=g)
    idx = (starts[..., None] + torch.arange(block)).reshape(B, -1)[:, :n]
    ratio = 100 * (a[idx].mean(1) / b[idx].mean(1) - 1)
    return [100 * (a.mean() / b.mean() - 1).item(), torch.quantile(ratio, 0.025).item(), torch.quantile(ratio, 0.975).item()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True, choices=['btc', 'rain', 'flow'])
    p.add_argument('--ctx', type=int, default=64)
    p.add_argument('--threads', type=int, default=2)
    a = p.parse_args()
    t_start = time.time()
    dd = prepare(a.data)
    clip0 = a.data in ('rain', 'flow')
    Kfit = torch.as_tensor(native_fit_quantiles(dd, a.ctx, a.threads))
    yfit = dd['v_fit'].double()
    params = {}
    for v, tau in (('gpd99', 0.99), ('gpd95', 0.95), ('gpd90', 0.90)):
        params[v] = {'upper': fit_gpd(Kfit.double(), yfit, tau, True), 'lower': fit_gpd(Kfit.double(), yfit, tau, False)}
        print(a.data, a.ctx, v, json.dumps(params[v]), flush=True)
    lv = levels()
    res = {'data': a.data, 'ctx': a.ctx, 'params': params, 'fit_windows': int(Kfit.shape[0]), 'eval': {}}
    for test in [a.data] + (['rain_fresh'] if a.data == 'rain' else []):
        dt = dd if test == a.data else prepare(test)
        K = torch.as_tensor(native_test_quantiles(test, a.ctx))
        y = dt['v_test']
        clim = summarize(climatology(dt), y, dt['thr'])
        past_ms = (long_context(dt, dt['f_test'], dt['P']) ** 2).mean(1)
        ev, per = {}, {}
        for v in ('shipped', 'clamp', 'gpd99', 'gpd95', 'gpd90'):
            Q = build(K, lv, v, params.get(v), clip0)
            m = quantile_metrics(Q, lv, y, dt['thr'], dt['v_bank'])
            r = summarize(m, y, dt['thr'], clim)
            r['size_bins'] = size_bins(m['m2'], y, past_ms)
            # tail-focused scores: quantile (pinball) loss at the extreme levels, x2 (CRPS units)
            lvt = torch.tensor(lv, dtype=torch.float64)
            for qq in (0.001, 0.01, 0.99, 0.999):
                j = int(torch.argmin((lvt - qq).abs()))
                e = y.double() - Q[..., j]
                r[f'pinball_{qq:g}'] = (2 * torch.maximum(qq * e, (qq - 1) * e)).mean().item()
            # per-window scores for paired bootstrap comparisons
            yd = y.double()
            exc = torch.stack([(yd.abs() > t) for t in dt['thr'].tolist()], -1).double()
            qe = m['p_exc'].clamp(1e-6, 1 - 1e-6)
            per[v] = {'crps': m['crps'].mean(1),
                      'logloss_0.01': -(exc[..., 0] * qe[..., 0].log() + (1 - exc[..., 0]) * (1 - qe[..., 0]).log()).mean(1),
                      'logloss_0.001': -(exc[..., 1] * qe[..., 1].log() + (1 - exc[..., 1]) * (1 - qe[..., 1]).log()).mean(1)}
            for qq in (0.001, 0.999):
                j = int(torch.argmin((lvt - qq).abs()))
                e = yd - Q[..., j]
                per[v][f'pinball_{qq:g}'] = (2 * torch.maximum(qq * e, (qq - 1) * e)).mean(1)
            ev[v] = r
            del Q, m
            print(f"{test} c{a.ctx} {v:8s} CRPS skill {r['crps_skill_pct']:+6.2f}%  ES(schaake) {r['es_schaake_vs_clim_pct']:+6.2f}%  "
                  f"size ratio {r['size_ratio']:7.2f}  calib p=1e-2 {r['p_exc_mean_0.01'] / max(r['freq_test_0.01'], 1e-12):.2f}  "
                  f"p=1e-3 {r['p_exc_mean_0.001'] / max(r['freq_test_0.001'], 1e-12):.2f}", flush=True)
        ev['paired_vs_shipped'] = {v: {k: block_bootstrap(per[v][k], per['shipped'][k]) for k in per[v]}
                                   for v in ('clamp', 'gpd99', 'gpd95', 'gpd90')}
        for v in ('gpd99', 'gpd95', 'gpd90'):
            print(test, a.ctx, v, 'vs shipped (% change, 95% CI):',
                  {k: '%+.1f [%+.1f, %+.1f]' % tuple(x) for k, x in ev['paired_vs_shipped'][v].items()}, flush=True)
        direct = json.load(open(OUT / f't0_{test}_c{a.ctx}.json'))
        ev['check_shipped_vs_direct_crps'] = [ev['shipped']['crps'], direct['crps']]
        res['eval'][test] = ev
    res['time'] = time.time() - t_start
    json.dump(res, open(OUT / f't0tail_{a.data}_c{a.ctx}.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
