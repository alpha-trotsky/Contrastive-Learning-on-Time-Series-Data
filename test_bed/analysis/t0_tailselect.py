"""Choose t0's tail per dataset and context WITHOUT looking at the test period.

The bank-period fit windows of analysis/t0_tailfix.py (evenly spaced in time)
are split in two halves: GPD tails are fitted on the earlier half and every
candidate (shipped, clamp, gpd99, gpd95, gpd90) is scored on the later half
with tail-focused scores:

    pinball loss at 0.999 (and 0.001 for the two-sided BTC series),
    log loss of the exceedance events {|v_h| > t_p}, p = 1e-2, 1e-3.

The selection criterion is the mean over these scores of log(score / score of
shipped); the candidate with the lowest value is chosen (shipped scores 0).
The chosen candidate's TEST results are then read from t0tail_<data>_c<L>.json
(where it was fitted on all fit windows), so "auto" is a fixed, pre-registered
rule rather than the best variant in hindsight.

Usage (from test_bed/):  python -m analysis.t0_tailselect
"""
import json
import math

import torch

from analysis.t0_data import OUT, prepare, _cdf
from analysis.t0_tailfix import build, fit_gpd, native_fit_quantiles
from analysis.t0_zero_shot import levels

CANDS = ['shipped', 'clamp', 'gpd99', 'gpd95', 'gpd90']
TAU = {'gpd99': 0.99, 'gpd95': 0.95, 'gpd90': 0.90}


def tail_scores(Q, lv, y, thr, two_sided):
    lvt = torch.tensor(lv, dtype=torch.float64)
    out = {}
    for qq in ((0.001, 0.999) if two_sided else (0.999,)):
        j = int(torch.argmin((lvt - qq).abs()))
        e = y - Q[..., j]
        out[f'pinball_{qq:g}'] = (2 * torch.maximum(qq * e, (qq - 1) * e)).mean().item()
    for p, t in zip((1e-2, 1e-3), thr.tolist()):
        pe = ((1 - _cdf(Q, lvt, t)) + _cdf(Q, lvt, -t)).clamp(1e-6, 1 - 1e-6)
        ex = (y.abs() > t).double()
        out[f'logloss_{p:g}'] = -(ex * pe.log() + (1 - ex) * (1 - pe).log()).mean().item()
    return out


def main():
    lv = levels()
    res = {}
    for data in ('btc', 'rain', 'flow'):
        dd = prepare(data)
        clip0 = data in ('rain', 'flow')
        for ctx in (64, 1024):
            K = torch.as_tensor(native_fit_quantiles(dd, ctx, 2)).double()
            y = dd['v_fit'].double()
            h = K.shape[0] // 2
            scores = {}
            for v in CANDS:
                params = None
                if v in TAU:
                    params = {'upper': fit_gpd(K[:h], y[:h], TAU[v], True), 'lower': fit_gpd(K[:h], y[:h], TAU[v], False)}
                Q = build(K[h:], lv, v, params, clip0)
                scores[v] = tail_scores(Q, lv, y[h:], dd['thr'], not clip0)
                del Q
            crit = {v: sum(math.log(scores[v][k] / scores['shipped'][k]) for k in scores[v]) / len(scores[v]) for v in CANDS}
            choice = min(crit, key=crit.get)
            tr = json.load(open(OUT / f't0tail_{data}_c{ctx}.json'))
            res[f'{data}_c{ctx}'] = {'validation_scores': scores, 'criterion': crit, 'choice': choice,
                                     'test': {t: {'chosen': ev[choice], 'paired_vs_shipped': ev['paired_vs_shipped'].get(choice)}
                                              for t, ev in tr['eval'].items()}}
            print(f'{data} c{ctx}: criterion ' + '  '.join(f'{v} {crit[v]:+.3f}' for v in CANDS) + f'  -> {choice}', flush=True)
            for t, ev in res[f'{data}_c{ctx}']['test'].items():
                pv = ev['paired_vs_shipped']
                print(f'    test {t}: ' + ('(= shipped)' if pv is None else
                      '  '.join(f'{k} {x[0]:+.1f} [{x[1]:+.1f}, {x[2]:+.1f}]' for k, x in pv.items())), flush=True)
    json.dump(res, open(OUT / 't0tail_selection.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
