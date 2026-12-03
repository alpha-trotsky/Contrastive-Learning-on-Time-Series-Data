"""Leave-one-dataset-out (LODO) power-law tail for t0-gamma.

SUPERSEDED by analysis/t0_tail_lodo2.py (its variant A is this rule; the pooled fit
below hit its xi = 3 bound because exceedances are divided by t0's near-zero spread).

The tail layer of analysis/t0_tailfix.py is fitted on bank-period windows of the
SAME series it is tested on, so "t0 + tail layer" is no longer zero-shot.  Here
the tail is fitted only on the OTHER two series and applied unchanged to the
held-out one.

To transfer across series the tail must be scale-free, so the additive term of
t0_tailfix (sigma = kappa r + kappa0, kappa0 in the units of each series) is
dropped:

    Q(u) = q_tau + kappa r / xi * [((1 - u)/(1 - tau))^(-xi) - 1],   u > tau,
    r = q_tau - q50 (from t0's own forecast for that window)

so z / r of an exceedance z is GPD(xi, kappa), whatever the series' units.  Two
numbers (xi, kappa) per context and threshold, pooled over the training series
(each series weighted equally; BTC contributes both tails, rain and flow their
upper tail).  Exceedances with r = 0 carry no scale and are left out of the
fit; for those windows the layer leaves t0's (zero-width) tail in place.

Variants, all scored against t0 as shipped on the same test windows:

    lodo99   tau = 0.99, fitted on the other two series   (primary: keeps all
             21 of t0's knots and only replaces its extrapolation rule; fixed
             before any LODO result was seen)
    lodo95   tau = 0.95, fitted on the other two series
    own99    tau = 0.99, same scale-free form fitted on the series itself
             (separates the cost of transfer from the cost of the form)

The in-domain, validation-selected tail of t0_tailselect is read back for
comparison.

Usage (from test_bed/):  python -m analysis.t0_tail_lodo --test btc --ctx 64
                         python -m analysis.t0_tail_lodo --collect
"""
import argparse
import json
import math

import torch

from analysis.t0_data import OUT, prepare, quantile_metrics
from analysis.t0_tailfix import _side, block_bootstrap, build, native_fit_quantiles, native_test_quantiles
from analysis.t0_zero_shot import levels

SERIES = ('btc', 'rain', 'flow')
SIDES = {'btc': (True, False), 'rain': (True,), 'flow': (True,)}
VARIANTS = {'lodo99': 0.99, 'lodo95': 0.95, 'own99': 0.99}


def ratios(name, ctx, tau):
    """Scale-free exceedances w = z / r on the bank-period fit windows of one series."""
    dd = prepare(name)
    K = torch.as_tensor(native_fit_quantiles(dd, ctx, 2)).double()
    y = dd['v_fit'].double()
    out, n_r0 = [], 0
    for upper in SIDES[name]:
        _, r, z = _side(K, y, tau, upper)
        m = z > 0
        n_r0 += int((m & (r <= 0)).sum())
        m = m & (r > 0)
        out.append(z[m] / r[m])
    return torch.cat(out), n_r0


def fit_pooled(ws):
    """GPD(xi, kappa) MLE on the pooled ratios, each series' mean log-likelihood weighted equally."""
    p = torch.tensor([0.2, 0.0], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([p], max_iter=500, line_search_fn='strong_wolfe')

    def nll():
        xi, k = p[0].clamp(-0.45, 3.0), p[1].exp()
        tot = 0
        for w in ws:
            t = 1 + xi * w / k
            ll = -k.log() - (1 / xi + 1) * torch.log(t.clamp_min(1e-12))
            tot = tot - ll.mean() + 1e6 * (t <= 0).double().sum()
        return tot / len(ws)

    def closure():
        opt.zero_grad()
        loss = nll()
        loss.backward()
        return loss
    for _ in range(3):
        opt.step(closure)
    return {'ok': True, 'xi': float(p[0].detach().clamp(-0.45, 3.0)), 'kappa': float(p[1].exp()), 'kappa0': 0.0,
            'n_exc': [int(w.numel()) for w in ws]}


def per_window(Q, lv, y, thr, bank):
    m = quantile_metrics(Q, lv, y, thr, bank)
    yd = y.double()
    lvt = torch.tensor(lv, dtype=torch.float64)
    exc = torch.stack([(yd.abs() > t) for t in thr.tolist()], -1).double()
    qe = m['p_exc'].clamp(1e-6, 1 - 1e-6)
    out = {'crps': m['crps'].mean(1)}
    for i, p in enumerate(('0.01', '0.001')):
        out[f'logloss_{p}'] = -(exc[..., i] * qe[..., i].log() + (1 - exc[..., i]) * (1 - qe[..., i]).log()).mean(1)
    for qq in (0.001, 0.999):
        j = int(torch.argmin((lvt - qq).abs()))
        e = yd - Q[..., j]
        out[f'pinball_{qq:g}'] = (2 * torch.maximum(qq * e, (qq - 1) * e)).mean(1)
    cal = {p: (m['p_exc'][..., i].mean() / (yd.abs() > thr[i]).double().mean()).item()
           for i, p in enumerate(('0.01', '0.001'))}
    return out, cal


def run(test, ctx):
    lv = levels()
    params, n_r0 = {}, {}
    for v, tau in VARIANTS.items():
        train = [s for s in SERIES if s != test] if v.startswith('lodo') else [test]
        ws = []
        for s in train:
            w, n0 = ratios(s, ctx, tau)
            ws.append(w)
            n_r0[f'{v}_{s}'] = n0
        pr = fit_pooled(ws)
        pr['train'] = train
        params[v] = {'upper': pr, 'lower': pr}
        print(test, ctx, v, json.dumps(pr), flush=True)
    clip0 = test in ('rain', 'flow')
    res = {'test': test, 'ctx': ctx, 'params': params, 'n_exc_with_r0_dropped': n_r0, 'eval': {}}
    for tset in [test] + (['rain_fresh'] if test == 'rain' else []):
        dt = prepare(tset)
        K = torch.as_tensor(native_test_quantiles(tset, ctx))
        y = dt['v_test']
        per, cal = {}, {}
        for v in ['shipped'] + list(VARIANTS):
            vb = 'shipped' if v == 'shipped' else {0.99: 'gpd99', 0.95: 'gpd95'}[VARIANTS[v]]
            Q = build(K, lv, vb, params.get(v), clip0)
            per[v], cal[v] = per_window(Q, lv, y, dt['thr'], dt['v_bank'])
            del Q
        ev = {'tail_calibration': cal,
              'paired_vs_shipped': {v: {k: block_bootstrap(per[v][k], per['shipped'][k]) for k in per[v]} for v in VARIANTS}}
        for v in VARIANTS:
            print(tset, ctx, v, {k: '%+.1f [%+.1f, %+.1f]' % tuple(x) for k, x in ev['paired_vs_shipped'][v].items()},
                  'calib', {k: round(x, 2) for k, x in cal[v].items()}, flush=True)
        res['eval'][tset] = ev
    json.dump(res, open(OUT / f't0lodo_{test}_c{ctx}.json', 'w'), indent=1)


def collect():
    sel = json.load(open(OUT / 't0tail_selection.json'))
    rows = []
    for test in SERIES:
        for ctx in (64, 1024):
            r = json.load(open(OUT / f't0lodo_{test}_c{ctx}.json'))
            s = sel[f'{test}_c{ctx}']
            for tset, ev in r['eval'].items():
                row = {'test': tset, 'ctx': ctx, 'in_domain_choice': s['choice'],
                       'in_domain': s['test'][tset]['paired_vs_shipped']}
                for v in VARIANTS:
                    row[v] = ev['paired_vs_shipped'][v]
                    row[v + '_params'] = {k: r['params'][v]['upper'][k] for k in ('xi', 'kappa', 'train')}
                row['tail_calibration'] = ev['tail_calibration']
                rows.append(row)
    json.dump(rows, open(OUT / 't0lodo_summary.json', 'w'), indent=1)
    keys = ('pinball_0.999', 'pinball_0.001', 'logloss_0.01', 'logloss_0.001', 'crps')
    for row in rows:
        print(f"{row['test']:10s} c{row['ctx']:<5d}")
        for v in ('in_domain',) + tuple(VARIANTS):
            x = row[v]
            print(f"   {v:9s} " + ('= shipped' if x is None else '  '.join(
                f"{k} {x[k][0]:+5.1f} [{x[k][1]:+5.1f},{x[k][2]:+5.1f}]" for k in keys
                if k in x and not (k == 'pinball_0.001' and row['test'] != 'btc'))))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--test', choices=SERIES)
    p.add_argument('--ctx', type=int, default=64)
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--collect', action='store_true')
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    if a.collect:
        collect()
    else:
        run(a.test, a.ctx)


if __name__ == '__main__':
    main()
