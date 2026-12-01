"""Contrastive bank forecasters for the t0 comparison (docs/t0_report.md).

Trains one score exactly as analysis/tail_sweep.py does (same scores, losses,
bank-energy term, optimiser and step count), then evaluates its bank forecast
softmax(s(u, .)) over the FULL bank with the shared per-step metrics of
analysis/t0_data.py, on the shared test windows (and, for rain, also on the
post-release 2026 Jena windows).

The past u can be
    raw    the note's past window (target + extra channels, standardised)
    t0a    frozen t0-gamma embedding of the past of the target (1024-d)
    t0b    t0a plus t0's scaler statistics [loc, log scale] (1026-d)
(t0a/t0b need analysis/t0_embed.py first).  t0 features exist only for the
N_HYB-window training subset, so `--subset hyb` trains a raw-past model on the
same subset as a control.

Usage (from test_bed/):
    python -m analysis.t0_contrastive --data btc --score tk --loss oneway --train hyb --lam 10 --encoder mlp
    python -m analysis.t0_contrastive --data btc --input t0b --ctx 1024 --score tk --train hyb --lam 10 --encoder mlp
"""
import argparse
import json
import math
import time

import torch
import torch.nn as nn
import yaml

from experiment import build_model
from analysis.tail_sweep import DEFAULT_LOSS, LogQuadratic, _Dims, es_loss, kl_loss, logits_fn
from analysis.t0_data import OUT, bank_metrics, long_context, prepare, size_bins, summarize
from analysis.t0_zero_shot import climatology


def features(kind, data, split, ctx, dd, idx=None):
    if kind == 'raw':
        u = dd['u_train'] if split in ('hyb', 'full') else dd['u_test']
        return (u[idx] if idx is not None else u).float()
    z = torch.load(OUT / 'emb' / f'{data}_{split}_c{ctx}.pt')
    e = z['emb'].float()
    if kind == 't0b':
        e = torch.cat([e, z['loc'][:, None], z['scale'].log()[:, None]], 1)
    return e


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True, choices=['btc', 'rain', 'flow'])
    p.add_argument('--input', default='raw', choices=['raw', 't0a', 't0b'])
    p.add_argument('--ctx', type=int, default=64, help='t0 context for t0a/t0b')
    p.add_argument('--subset', default=None, choices=['full', 'hyb'], help='default: full for raw, hyb for t0 inputs')
    p.add_argument('--score', choices=list(DEFAULT_LOSS), required=True)
    p.add_argument('--loss', choices=['oneway', 'twoway', 'joint'], default=None)
    p.add_argument('--train', choices=['kl', 'es', 'hyb'], default='kl')
    p.add_argument('--lam', type=float, default=10.0)
    p.add_argument('--es_bank', type=int, default=1024)
    p.add_argument('--encoder', choices=['linear', 'mlp'], default='mlp')
    p.add_argument('--hidden', type=int, default=256)
    p.add_argument('--depth', type=int, default=2)
    p.add_argument('--steps', type=int, default=15000)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--batch', type=int, default=256)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--force', action='store_true')
    a = p.parse_args()
    a.loss = a.loss or DEFAULT_LOSS[a.score]
    a.subset = a.subset or ('full' if a.input == 'raw' else 'hyb')
    if a.input != 'raw' and a.subset != 'hyb':
        raise SystemExit('t0 features exist only for the hyb subset')
    torch.set_num_threads(a.threads)
    inp = a.input + (f'c{a.ctx}' if a.input != 'raw' else '')
    tag = (f"cl_{a.data}_{inp}_{a.subset}_{a.score}-{a.loss}_{a.train}" + (f'{a.lam:g}' if a.train == 'hyb' else '')
           + f"_{a.encoder}_s{a.seed}")
    if (OUT / f'{tag}.json').exists() and not a.force:
        print(f'{tag}: exists'); return
    t_start = time.time()
    dd = prepare(a.data)
    v_tr = dd['v_train'].float()
    if a.subset == 'hyb':
        idx = dd['hyb_idx']
        u_tr, v_tr = features(a.input, a.data, 'hyb', a.ctx, dd, idx), v_tr[idx]
    else:
        u_tr = features('raw', a.data, 'full', a.ctx, dd)
    n_train = u_tr.shape[0]
    assert n_train == v_tr.shape[0], (n_train, v_tr.shape)

    torch.manual_seed(a.seed)
    cfg = yaml.safe_load(open('config.yaml'))['model']
    if a.encoder == 'mlp':
        cfg.update(type='mlp_clip', hidden=a.hidden, depth=a.depth, skip=True)
    du, dv = u_tr.shape[1], v_tr.shape[1]
    model = build_model(cfg, _Dims(du, dv))
    if a.score == 'tk':
        model.log_beta = nn.Parameter(torch.tensor(math.log(4.0)))
    if a.score == 'tk2':
        model = LogQuadratic(model, du, dv)
    if hasattr(model, 'set_input_stats'):
        model.set_input_stats(u_tr, v_tr)
    es_unit = torch.cdist(v_tr[:2000], v_tr[2000:4000]).mean().item()
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    hist = []
    for step in range(a.steps):
        i = torch.randint(0, n_train, (a.batch,))
        u, v = u_tr[i], v_tr[i]
        gu = model.encode_u(u)
        loss = torch.zeros(())
        l_kl = l_es = None
        if a.train in ('kl', 'hyb'):
            l_kl = kl_loss(logits_fn(model, a.score, gu, model.encode_v(v)), a.loss)
            loss = loss + l_kl
        if a.train in ('es', 'hyb'):
            vb = v_tr[torch.randint(0, n_train, (a.es_bank,))]
            l_es = es_loss(logits_fn(model, a.score, gu, model.encode_v(vb)), torch.cdist(v, vb), torch.cdist(vb, vb)) / es_unit
            loss = loss + (a.lam if a.train == 'hyb' else 1.0) * l_es
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 500 == 0 or step == a.steps - 1:
            hist.append({'step': step, 'loss': loss.item(), 'kl': l_kl.item() if l_kl is not None else None,
                         'es': l_es.item() if l_es is not None else None})
    model.eval()
    t_train = time.time() - t_start

    res = {'args': vars(a), 'tag': tag, 'n_train': n_train, 'time_train': t_train,
           'logit_scale': model.logit_scale.exp().item(),
           'beta': (1 + model.log_beta.exp()).item() if a.score in ('tk', 'tk2') else None, 'hist': hist, 'eval': {}}
    with torch.no_grad():
        bank = dd['v_bank']
        gv = torch.cat([model.encode_v(bank[s:s + 20000].float()) for s in range(0, bank.shape[0], 20000)])
    for test in ([a.data] + (['rain_fresh'] if a.data == 'rain' else [])):
        dt = dd if test == a.data else prepare(test)
        u_te = features(a.input, test, 'test', a.ctx, dt) if a.input != 'raw' else dt['u_test'].float()
        fn = lambda uc: logits_fn(model, a.score, model.encode_u(uc), gv)
        m = bank_metrics(fn, u_te, dt['v_test'], bank, dt['thr'], seed=a.seed)
        clim = summarize(climatology(dt), dt['v_test'], dt['thr'])
        r = summarize(m, dt['v_test'], dt['thr'], clim)
        past_ms = (long_context(dt, dt['f_test'], dt['P']) ** 2).mean(1)
        r['size_bins'] = size_bins(m['m2'], dt['v_test'], past_ms)
        r['ess_median'] = m['ess'].median().item()
        r['wmax_mean'] = m['wmax'].mean().item()
        res['eval'][test] = r
        torch.save({k: v.float() for k, v in m.items()}, OUT / f'{tag}_{test}_metrics.pt')
        print(f"{tag} on {test}: CRPS skill {r['crps_skill_pct']:+.2f}%  ES vs clim {r['es_vs_clim_pct']:+.2f}%  "
              f"size rho {r['size_spearman']:.3f}  over-forecast p=1e-3 {r['overforecast_vs_p_0.001']:.2f}", flush=True)
    res['time_total'] = time.time() - t_start
    json.dump(res, open(OUT / f'{tag}.json', 'w'), indent=1)
    print(f'{tag}: train {t_train:.0f}s total {res["time_total"]:.0f}s', flush=True)


if __name__ == '__main__':
    main()
