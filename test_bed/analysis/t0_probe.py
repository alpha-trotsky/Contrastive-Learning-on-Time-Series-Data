"""Linear probe: how much does each past representation say about the SIZE of the future?

Target: s = log(mean_h v_h^2 + c), with c the 5% quantile of the positive
values of mean_h v_h^2 over the probe's training windows (rain futures are
mostly exactly zero).  Ridge regression is fitted on the N_HYB training
windows (penalty chosen on the last 20% of them, in time) and evaluated on the
test windows: R^2 of s and the Spearman correlation of the prediction with
mean_h v_h^2 (the same "size rho" as the forecast tables).

Feature sets
    past_ms    log(mean of the squared past of the target + c): 1 number
    raw        the note's past window u (target + extra channels)
    t0a_c{L}   t0 embedding (1024-d), context L
    t0b_c{L}   t0a + t0's scaler [loc, log scale]

Usage (from test_bed/):  python -m analysis.t0_probe --data btc
"""
import argparse
import json

import numpy as np
import torch
from scipy.stats import spearmanr

from analysis.t0_data import OUT, long_context, prepare


def ridge_fit(X, y, lam):
    mu, sd = X.mean(0), X.std(0).clamp_min(1e-8)
    Z = (X - mu) / sd
    A = Z.T @ Z + lam * Z.shape[0] * torch.eye(Z.shape[1], dtype=Z.dtype)
    w = torch.linalg.solve(A, Z.T @ (y - y.mean()))
    return lambda Xn: ((Xn - mu) / sd) @ w + y.mean()


def probe(Xtr, ytr, Xte, yte, r2te):
    n = Xtr.shape[0]
    k = int(0.8 * n)
    best = None
    for lam in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
        f = ridge_fit(Xtr[:k], ytr[:k], lam)
        err = ((f(Xtr[k:]) - ytr[k:]) ** 2).mean().item()
        if best is None or err < best[0]:
            best = (err, lam)
    f = ridge_fit(Xtr, ytr, best[1])
    pred = f(Xte)
    r2 = 1 - ((pred - yte) ** 2).mean().item() / yte.var().item()
    return {'R2_log_size': r2, 'size_spearman': float(spearmanr(pred.numpy(), r2te.numpy()).statistic), 'lam': best[1]}


def feats(kind, name, split, dd, idx_tr):
    if kind == 'raw':
        return (dd['u_train'][idx_tr] if split == 'hyb' else dd['u_test']).double()
    v, c = kind.split('_c')
    z = torch.load(OUT / 'emb' / f'{name}_{split}_c{c}.pt')
    e = z['emb'].double()
    if v == 't0b':
        e = torch.cat([e, z['loc'][:, None].double(), z['scale'].log()[:, None].double()], 1)
    return e


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True, choices=['btc', 'rain', 'flow'])
    a = p.parse_args()
    dd = prepare(a.data)
    tests = [(a.data, dd)] + ([('rain_fresh', prepare('rain_fresh'))] if a.data == 'rain' else [])
    idx = dd['hyb_idx']
    r2_tr = (dd['v_train'][idx].double() ** 2).mean(1)
    c = torch.quantile(r2_tr[r2_tr > 0], 0.05).item()
    ytr = (r2_tr + c).log()
    pm_tr = torch.as_tensor((long_context(dd, dd['f_hyb'], dd['P']) ** 2).mean(1))
    res = {'c': c}
    for name, dt in tests:
        r2te = (dt['v_test'].double() ** 2).mean(1)
        yte = (r2te + c).log()
        pm_te = torch.as_tensor((long_context(dt, dt['f_test'], dt['P']) ** 2).mean(1))
        out = {'past_ms': probe((pm_tr + c).log()[:, None], ytr, (pm_te + c).log()[:, None], yte, r2te)}
        for kind in ['raw', 't0a_c64', 't0b_c64', 't0a_c1024', 't0b_c1024']:
            try:
                out[kind] = probe(feats(kind, a.data, 'hyb', dd, idx), ytr, feats(kind, name, 'test', dt, None), yte, r2te)
            except FileNotFoundError as e:
                out[kind] = None
                print('missing', e)
        res[name] = out
        for k, v in out.items():
            if v:
                print(f"{name:10s} {k:10s} R2(log size) {v['R2_log_size']:+.3f}  size rho {v['size_spearman']:.3f}", flush=True)
    json.dump(res, open(OUT / f'probe_{a.data}.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
