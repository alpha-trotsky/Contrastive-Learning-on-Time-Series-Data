"""A one-parameter power-law version of t0's own tail rule, chosen without the test series.

SUPERSEDED by analysis/t0_tail_lodo2.py (its variant A is this rule; the pooled fit
below hit its xi = 3 bound because exceedances are divided by t0's near-zero spread).

t0 extends its quantiles beyond q0.99 by (t0.quantile.extend_quantile_tails)

    Q(u) = q99 + s log(0.01 / (1 - u)),          s = (q99 - q95) / log 5

(mirrored below q0.01).  Its generalized-Pareto counterpart with the SAME slope at q0.99 is

    Q(u) = q99 + s / xi [((1 - u) / 0.01)^(-xi) - 1],

which is t0's rule at xi = 0 and a power law with tail index 1/xi for xi > 0.  Nothing is
fitted: the threshold and the scale come from t0's own knots, and xi is one global number.
For the non-negative series (rain, flow) only the upper tail is changed.

This script scores a grid of xi on

  * the bank-period fit windows of every series (tail scores of analysis/t0_tailselect:
    pinball loss at q0.999 [and q0.001 for BTC], log loss of the exceedance events), and
  * the test windows (the scores of analysis/t0_tailfix, paired with t0 as shipped,
    95% moving-block bootstrap intervals).

Leave-one-dataset-out choice: for each held-out series, xi is the grid value with the best
mean validation criterion (mean log score ratio vs shipped) on the OTHER two series' fit
windows.  The choice therefore never sees the held-out series.

Usage (from test_bed/):  python -m analysis.t0_tail_xi --data btc --ctx 64     (one series)
                         python -m analysis.t0_tail_xi --collect              (LODO choice + table)
"""
import argparse
import json
import math

import torch

from analysis.t0_data import OUT, prepare
from analysis.t0_tail_lodo import per_window
from analysis.t0_tailfix import block_bootstrap, build, native_fit_quantiles, native_test_quantiles
from analysis.t0_tailselect import tail_scores
from analysis.t0_zero_shot import NATIVE, levels

GRID = (0.1, 0.2, 0.3, 0.5, 0.75, 1.0)
SERIES = ('btc', 'rain', 'flow')


def build_xi(K, lv, xi, clip0):
    Q = build(K, lv, 'shipped', None, clip0)
    if xi == 0:
        return Q
    K = K.double()
    lv = torch.as_tensor(lv, dtype=torch.float64)
    kn = NATIVE
    hi, lo = lv > kn[-1], lv < kn[0]
    sr = ((K[..., -1] - K[..., -2]) / math.log((1 - kn[-2]) / (1 - kn[-1]))).clamp_min(0)
    Q[..., hi] = K[..., -1:] + sr[..., None] / xi * (((1 - lv[hi]) / (1 - kn[-1])) ** (-xi) - 1)
    if not clip0:
        sl = ((K[..., 1] - K[..., 0]) / math.log(kn[1] / kn[0])).clamp_min(0)
        Q[..., lo] = K[..., :1] - sl[..., None] / xi * ((lv[lo] / kn[0]) ** (-xi) - 1)
    if clip0:
        Q = Q.clamp_min(0)
    return Q


def run(data, ctx):
    lv = levels()
    clip0 = data in ('rain', 'flow')
    dd = prepare(data)
    Kf = torch.as_tensor(native_fit_quantiles(dd, ctx, 2)).double()
    yf = dd['v_fit'].double()
    val = {}
    for xi in (0.0,) + GRID:
        val[xi] = tail_scores(build_xi(Kf, lv, xi, clip0), lv, yf, dd['thr'], not clip0)
    crit = {xi: sum(math.log(val[xi][k] / val[0.0][k]) for k in val[xi]) / len(val[xi]) for xi in GRID}
    print(data, ctx, 'validation criterion', {k: round(v, 3) for k, v in crit.items()}, flush=True)
    res = {'data': data, 'ctx': ctx, 'validation_scores': {str(k): v for k, v in val.items()},
           'criterion': {str(k): v for k, v in crit.items()}, 'eval': {}}
    for tset in [data] + (['rain_fresh'] if data == 'rain' else []):
        dt = dd if tset == data else prepare(tset)
        K = torch.as_tensor(native_test_quantiles(tset, ctx))
        y = dt['v_test']
        per, cal = {}, {}
        for xi in (0.0,) + GRID:
            Q = build_xi(K, lv, xi, clip0)
            per[xi], cal[xi] = per_window(Q, lv, y, dt['thr'], dt['v_bank'])
            del Q
        res['eval'][tset] = {
            'tail_calibration': {str(k): v for k, v in cal.items()},
            'paired_vs_shipped': {str(xi): {k: block_bootstrap(per[xi][k], per[0.0][k]) for k in per[xi]} for xi in GRID}}
        for xi in GRID:
            print(tset, ctx, xi, {k: '%+.1f [%+.1f, %+.1f]' % tuple(x)
                                  for k, x in res['eval'][tset]['paired_vs_shipped'][str(xi)].items()}, flush=True)
    json.dump(res, open(OUT / f't0xi_{data}_c{ctx}.json', 'w'), indent=1)


def collect():
    rows = []
    for ctx in (64, 1024):
        r = {d: json.load(open(OUT / f't0xi_{d}_c{ctx}.json')) for d in SERIES}
        for held in SERIES:
            others = [d for d in SERIES if d != held]
            crit = {xi: sum(r[d]['criterion'][str(xi)] for d in others) / 2 for xi in GRID}
            choice = min(crit, key=crit.get)
            own = min(GRID, key=lambda xi: r[held]['criterion'][str(xi)])
            for tset, ev in r[held]['eval'].items():
                rows.append({'test': tset, 'ctx': ctx, 'lodo_xi': choice, 'lodo_criterion': crit,
                             'own_best_xi_on_validation': own,
                             'lodo': ev['paired_vs_shipped'][str(choice)],
                             'all_xi': ev['paired_vs_shipped'],
                             'tail_calibration': {'shipped': ev['tail_calibration']['0.0'],
                                                  'lodo': ev['tail_calibration'][str(choice)]}})
    json.dump(rows, open(OUT / 't0xi_summary.json', 'w'), indent=1)
    keys = ('crps', 'pinball_0.999', 'pinball_0.001', 'logloss_0.01', 'logloss_0.001')
    for row in rows:
        x = row['lodo']
        print(f"{row['test']:10s} c{row['ctx']:<5d} LODO xi={row['lodo_xi']} (own best {row['own_best_xi_on_validation']})  " +
              '  '.join(f"{k} {x[k][0]:+5.1f} [{x[k][1]:+5.1f},{x[k][2]:+5.1f}]" for k in keys
                        if not (k == 'pinball_0.001' and row['test'] != 'btc')))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', choices=SERIES)
    p.add_argument('--ctx', type=int, default=64)
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--collect', action='store_true')
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    collect() if a.collect else run(a.data, a.ctx)


if __name__ == '__main__':
    main()
