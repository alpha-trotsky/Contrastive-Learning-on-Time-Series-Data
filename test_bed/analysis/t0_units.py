"""t0-gamma's std floor is in INPUT units: the same BTC series given as raw log returns
(std ~1e-3, below the 0.01 floor) and in v units (RMS 1), scored in the same units.

Usage (from test_bed/):  python -m analysis.t0_units
"""
import json

import numpy as np
import torch

from analysis.t0_data import OUT, long_context, prepare
from evaluation.scoring import crps


def main():
    torch.set_num_threads(2)
    from t0 import T0Forecaster
    model = T0Forecaster.from_pretrained('theforecastingcompany/t0-gamma').eval()
    dd = prepare('btc')
    n = 1000
    sel = np.linspace(0, len(dd['f_test']) - 1, n).round().astype(int)
    y = dd['v_test'][sel].double()
    lv = [(i + 0.5) / 200 for i in range(200)]
    res = {'v_scale': dd['v_scale'], 'n': n}
    for ctx in (64, 1024):
        c = long_context(dd, dd['f_test'][sel], ctx)
        for name, mult in (('v_units', 1.0), ('raw_returns', dd['v_scale'])):
            Q = torch.cat([model.predict(torch.as_tensor(c[s:s + 100] * mult, dtype=torch.float32), horizon=16,
                                         quantile_levels=lv, symmetric_averaging=True).quantiles
                           for s in range(0, n, 100)]).double() / mult          # back to v units
            S = Q.permute(0, 2, 1)                                                # (n, M, F) stratified samples
            res[f'{name}_c{ctx}'] = {'crps': crps(S, y).mean().item(),
                                     'spread_q90_q10': (Q[..., 179] - Q[..., 19]).mean().item()}
        print(ctx, res[f'v_units_c{ctx}'], res[f'raw_returns_c{ctx}'], flush=True)
    res['realised_q90_q10'] = (torch.quantile(y.flatten(), 0.9) - torch.quantile(y.flatten(), 0.1)).item()
    json.dump(res, open(OUT / 't0_units_btc.json', 'w'), indent=1)
    print(res)


if __name__ == '__main__':
    main()
