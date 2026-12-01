"""t0-gamma zero-shot on the real heavy-tailed series (docs/t0_report.md).

For each test window t0 gets the past of the TARGET only, in v units (see
analysis/t0_data.py), at context 64 (the note's past window) or 1024 (cut
from the same series; steps outside the window's segment are NaN = missing).
Settings follow the tfc-t0 README's recommendations except snap_integers
(the inputs are rescaled, so integer snapping does not apply):
symmetric_averaging=True, clip_nonnegative=True (both act only when the
history allows it: averaging is skipped when the history minimum is 0,
clipping only when the history is non-negative).

t0 is asked for 1000 stratified quantile levels (i + 0.5)/1000, which serve as
marginal samples, plus extreme levels 1e-6 .. 1e-4 for the tail
probabilities.  Every level outside [0.01, 0.99] comes from t0's own
exponential tail extrapolation.

Usage (from test_bed/):
    python -m analysis.t0_zero_shot --data btc --ctx 64
"""
import argparse
import json
import time

import numpy as np
import torch

from analysis.t0_data import (OUT, M_SAMPLES, TAIL_P, bank_metrics, long_context, prepare,
                              quantile_metrics, size_bins, summarize)

NATIVE = [0.01] + [round(0.05 * i, 2) for i in range(1, 20)] + [0.99]
EXTREME = [1e-6, 1e-5, 1e-4, 1e-3, 1 - 1e-3, 1 - 1e-4, 1 - 1e-5, 1 - 1e-6]


def levels():
    strat = [(i + 0.5) / M_SAMPLES for i in range(M_SAMPLES)]
    return sorted(set(strat + EXTREME + NATIVE))


def climatology(dd, seed=0):
    f = OUT / f"clim_{dd['name']}.pt"
    if f.exists():
        return torch.load(f)
    m = bank_metrics(None, dd['u_test'], dd['v_test'], dd['v_bank'], dd['thr'], seed=seed)
    f.parent.mkdir(parents=True, exist_ok=True)
    torch.save(m, f)
    return m


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--ctx', type=int, default=64)
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--no_sym', action='store_true', help='turn off symmetric averaging')
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    from t0 import T0Forecaster
    t_start = time.time()
    dd = prepare(a.data)
    clim_m = climatology(dd)
    y, thr = dd['v_test'], dd['thr']
    clim = summarize(clim_m, y, thr)

    model = T0Forecaster.from_pretrained('theforecastingcompany/t0-gamma').eval()
    lv = levels()
    ctx = long_context(dd, dd['f_test'], a.ctx)
    Q = np.empty((ctx.shape[0], dd['F'], len(lv)), np.float32)
    for s in range(0, ctx.shape[0], a.batch):
        out = model.predict(torch.as_tensor(ctx[s:s + a.batch], dtype=torch.float32), horizon=dd['F'],
                            quantile_levels=lv, symmetric_averaging=not a.no_sym,
                            clip_nonnegative=True, snap_integers=False)
        Q[s:s + a.batch] = out.quantiles.numpy()
        if s % (a.batch * 10) == 0:
            print(f'{a.data} ctx {a.ctx}: {s + a.batch}/{ctx.shape[0]}  {time.time() - t_start:.0f}s', flush=True)
    t_pred = time.time() - t_start
    m = quantile_metrics(Q, lv, y, thr, dd['v_bank'])
    res = summarize(m, y, thr, clim)
    # coarse CRPS from the 21 native levels only (2 x mean pinball loss), as a check
    lv_t = torch.tensor(lv, dtype=torch.float64)
    nat = [int(torch.argmin((lv_t - q).abs())) for q in NATIVE]
    Qn = torch.as_tensor(Q[..., nat]).double()
    tau = torch.tensor(NATIVE, dtype=torch.float64)
    e = y.double()[..., None] - Qn
    res['crps_native21_pinball'] = (2 * torch.maximum(tau * e, (tau - 1) * e)).mean().item()
    # PIT-style coverage of central intervals, per step pooled
    cov = {}
    for lo, hi in ((0.25, 0.75), (0.05, 0.95), (0.01, 0.99), (0.001, 0.999)):
        il = int(torch.argmin((lv_t - lo).abs())); ih = int(torch.argmin((lv_t - hi).abs()))
        inside = (y.double() >= torch.as_tensor(Q[..., il]).double()) & (y.double() <= torch.as_tensor(Q[..., ih]).double())
        cov[f'{hi - lo:.3f}'] = inside.double().mean().item()
    res['coverage'] = cov
    past_ms = (long_context(dd, dd['f_test'], dd['P']) ** 2).mean(1)
    res['size_bins'] = size_bins(m['m2'], y, past_ms)
    res['clim'] = clim
    res['clim_size_bins'] = size_bins(clim_m['m2'], y, past_ms)
    res.update(model='t0-gamma', data=a.data, ctx=a.ctx, symmetric_averaging=not a.no_sym, n_test=int(y.shape[0]),
               range_test=dd['range_test'], thr=thr.tolist(), tail_p=list(TAIL_P),
               frac_ctx_missing=float(np.isnan(ctx).mean()), time_predict=t_pred, time_total=time.time() - t_start)
    tag = f"t0_{a.data}_c{a.ctx}" + ('_nosym' if a.no_sym else '')
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / f'{tag}.json', 'w'), indent=1)
    torch.save({k: v.float() for k, v in m.items()}, OUT / f'{tag}_metrics.pt')
    # a small quantile set for plots: native levels + 0.001/0.999
    keep = sorted(set(nat + [int(torch.argmin((lv_t - q).abs())) for q in (0.001, 0.999, 0.0001, 0.9999)]))
    np.savez_compressed(OUT / f'{tag}_quantiles.npz', q=Q[..., keep], levels=np.array(lv)[keep], y=y.numpy(),
                        t=dd['t_test'])
    print(f"{tag}: CRPS skill {res['crps_skill_pct']:+.2f}%  ES(schaake) vs clim {res['es_schaake_vs_clim_pct']:+.2f}%  "
          f"size rho {res['size_spearman']:.3f} (clim {clim['size_spearman']:.3f})  "
          f"over-forecast p=1e-3 {res['overforecast_vs_p_0.001']:.2f} (test freq {res['freq_test_0.001'] / 1e-3:.2f}x p)  "
          f"{time.time() - t_start:.0f}s", flush=True)


if __name__ == '__main__':
    main()
