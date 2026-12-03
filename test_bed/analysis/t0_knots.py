"""t0-gamma's 21 native quantile knots on the test and bank-period fit windows.

The tail experiments (t0_tailfix, t0_tail_lodo, t0_tail_lodo2) only need t0's own
knots q0.01, q0.05, ..., q0.95, q0.99: every other level is rebuilt from them with
t0's interpolation / extrapolation rule (t0_tailfix.build).  This regenerates the
two cached files those scripts read, without the 1000-level zero-shot run:

    results/t0_report/t0_{data}_c{ctx}_quantiles.npz     test windows  (levels = NATIVE)
    results/t0_report/native/{data}_fit_c{ctx}.npz        bank-period fit windows

Usage (from test_bed/):  python -m analysis.t0_knots --data btc --ctx 64 [--threads 1]
"""
import argparse
import time

import numpy as np
import torch

from analysis.t0_data import OUT, long_context, prepare
from analysis.t0_tailfix import native_fit_quantiles
from analysis.t0_zero_shot import NATIVE


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True, choices=['btc', 'rain', 'flow', 'rain_fresh'])
    p.add_argument('--ctx', type=int, default=64)
    p.add_argument('--threads', type=int, default=1)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    t0_ = time.time()
    dd = prepare(a.data)
    f = OUT / f't0_{a.data}_c{a.ctx}_quantiles.npz'
    if not f.exists():
        from t0 import T0Forecaster
        model = T0Forecaster.from_pretrained('theforecastingcompany/t0-gamma').eval()
        c = long_context(dd, dd['f_test'], a.ctx)
        Q = []
        for s in range(0, c.shape[0], 128):
            out = model.predict(torch.as_tensor(c[s:s + 128], dtype=torch.float32), horizon=dd['F'],
                                quantile_levels=NATIVE, symmetric_averaging=True, clip_nonnegative=True,
                                snap_integers=False)
            Q.append(out.quantiles.numpy())
        np.savez_compressed(f, q=np.concatenate(Q), levels=np.array(NATIVE), y=dd['v_test'].numpy(), t=dd['t_test'])
    print(a.data, a.ctx, 'test knots', f'{time.time() - t0_:.0f}s', flush=True)
    if a.data != 'rain_fresh':
        native_fit_quantiles(dd, a.ctx, a.threads)
        print(a.data, a.ctx, 'fit knots', f'{time.time() - t0_:.0f}s', flush=True)


if __name__ == '__main__':
    main()
