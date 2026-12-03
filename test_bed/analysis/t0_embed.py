"""Frozen t0-gamma past embeddings for the hybrid forecaster (docs/t0_report.md).

The embedding of a past is the output of t0's transformer stack (1024-d) at
the LAST CONTEXT PATCH, the token t0 itself decodes into the next 32 steps.
t0 computes it from the standardised context arcsinh((x - loc)/scale), where
loc and scale are the context's causal mean and std (std clamped at 0.01 in
input units), so the embedding carries almost no information about the
absolute size of the past.  We also store (loc, scale) at the last context
step, so that

    variant a   features = embedding                      (1024-d)
    variant b   features = [embedding, loc, log scale]    (1026-d)

The context is the past of the target only, in v units, as in
analysis/t0_zero_shot.py; one forward pass, no symmetric averaging.

Usage (from test_bed/):
    python -m analysis.t0_embed --data btc --ctx 64          # hybrid-train subset + test set
    python -m analysis.t0_embed --data rain_fresh --ctx 64   # test set only
"""
import argparse
import time

import numpy as np
import torch

from analysis.t0_data import OUT, long_context, prepare

EPS = 0.01          # t0-gamma's scaler_eps (std_clamp mode)


def scaler_stats(ctx):
    """t0's causal loc/scale at the last context step = mean and sample std of the valid context."""
    loc = np.nanmean(ctx, 1)
    n = np.isfinite(ctx).sum(1)
    var = np.nansum((ctx - loc[:, None]) ** 2, 1) / np.clip(n - 1, 1, None)
    return loc, np.maximum(np.sqrt(var), EPS)


def embed(model, ctx, F, batch, log_every=20):
    cap = {}
    h = model.transformer.register_forward_hook(lambda mod, i, o: cap.__setitem__('e', o))
    L = ctx.shape[1]
    assert L % model.patch_size == 0
    j = L // model.patch_size - 1                          # last context patch
    out = np.empty((ctx.shape[0], cap.get('dim', 1024)), np.float16)
    t0 = time.time()
    try:
        for k, s in enumerate(range(0, ctx.shape[0], batch)):
            model.predict(torch.as_tensor(ctx[s:s + batch], dtype=torch.float32), horizon=F,
                          quantile_levels=[0.5], symmetric_averaging=False)
            e = cap['e']
            assert e.shape[0] == min(batch, ctx.shape[0] - s) and e.shape[1] == j + 2, e.shape
            out[s:s + batch] = e[:, j].float().numpy().astype(np.float16)
            if k % log_every == 0:
                print(f'  {s + batch}/{ctx.shape[0]}  {time.time() - t0:.0f}s', flush=True)
    finally:
        h.remove()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--ctx', type=int, default=64)
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--threads', type=int, default=4)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    from t0 import T0Forecaster
    dd = prepare(a.data)
    model = T0Forecaster.from_pretrained('theforecastingcompany/t0-gamma').eval()
    (OUT / 'emb').mkdir(parents=True, exist_ok=True)
    splits = [('test', dd['f_test'])] + ([('hyb', dd['f_hyb'])] if 'f_hyb' in dd else [])
    for split, f in splits:
        path = OUT / 'emb' / f'{a.data}_{split}_c{a.ctx}.pt'
        if path.exists():
            print(f'{path}: exists'); continue
        ctx = long_context(dd, f, a.ctx)
        t = time.time()
        print(f'{a.data} {split} ctx {a.ctx}: {ctx.shape[0]} windows', flush=True)
        e = embed(model, ctx, dd['F'], a.batch)
        loc, scale = scaler_stats(ctx)
        torch.save({'emb': torch.as_tensor(e), 'loc': torch.as_tensor(loc, dtype=torch.float32),
                    'scale': torch.as_tensor(scale, dtype=torch.float32), 'f': torch.as_tensor(f),
                    'ctx': a.ctx, 'time': time.time() - t}, path)
        print(f'{path}: {time.time() - t:.0f}s', flush=True)


if __name__ == '__main__':
    main()
