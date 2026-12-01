"""Shared data and metrics for the t0 comparison (docs/t0_report.md).

Everything that is compared -- t0 zero-shot, the contrastive bank forecasters
of the score-tails note, and the t0-encoder hybrids -- is scored on the SAME
test windows with the SAME per-step metrics, computed here.

Data
----
`prepare(name)` wraps modalities.heavy_real.load with the note's defaults
(past 64, future 16) and adds what t0 needs:

  * the index in the cleaned series of each window's first future step, so a
    LONGER past (context 1024) can be cut for t0;
  * a fixed evaluation set: N_TEST windows evenly spaced in time over the test
    split (the note samples 500 at random per seed; we use more windows because
    the tail metrics count rare events);
  * a fixed training subset for the hybrids: N_HYB windows evenly spaced over
    the training split (t0 forward passes at context 1024 cost ~65 ms each on
    this CPU, so the hybrids cannot use all ~150-200k training windows; a
    raw-past control is trained on the same subset).

`prepare('rain_fresh')` is the post-release Jena test set: the station's rolling
2026 file, windows whose past starts on or after 2026-10-01 (t0's paper was
submitted on 2026-09-21), normalised with the statistics of the original
rain training period, and scored against the original rain bank.

All values handed to t0 are in v units (target / v_scale, v_scale = RMS of the
target over the training period).  t0's scaler clamps the context std at 0.01
in INPUT units, so raw BTC one-minute returns (std ~1e-3) would be distorted;
in v units the floor sits at 1% of the series' RMS.

Metrics (per test window; all lower-is-better scores are fair sample estimators)
-------
  crps        (n, 16)  per-step CRPS from M marginal samples
  es          (n,)     16-step energy score (needs whole paths: native for bank
                       forecasts; for t0 only through an explicit copula)
  p_exc       (n, 16, len(TAIL_P))  forecast P(|v_h| > t_p); t_p is the (1-p)
                       quantile of |v| pooled over steps of the train+bank futures
  m2          (n,)     forecast E[mean_h v_h^2] (marginals suffice): the forecast
                       "size", compared with the realised mean_h y_h^2
"""
import io
import zipfile
from pathlib import Path

import numpy as np
import torch

from modalities.heavy_real import DATA_DIR, DEFAULTS, load, load_series

N_TEST = 5000
N_HYB = 40000
TAIL_P = (1e-2, 1e-3)
M_SAMPLES = 1000
FRESH_START = np.datetime64('2026-10-01T00:00:00')
LIVE_ZIP = DATA_DIR / 'raw' / 'jena_live' / 'mpi_roof_2026.zip'     # snapshot of bgc-jena.mpg.de/wetter/mpi_roof.zip
OUT = Path('results/t0_report')


def _even(n_avail, n):
    if n_avail <= n:
        return np.arange(n_avail)
    return np.linspace(0, n_avail - 1, n).round().astype(np.int64)


def _live_rain_series():
    """The rolling 2026 Jena file, cleaned exactly like heavy_real._build_rain."""
    import pandas as pd
    cols = ['rain (mm)', 'rh (%)', 'p (mbar)']
    with zipfile.ZipFile(LIVE_ZIP) as z:
        names = [n for n in z.namelist() if n.lower().endswith('.csv')]
        df = pd.read_csv(io.BytesIO(z.read(names[0])), encoding='latin-1')
    df.columns = [c.strip() for c in df.columns]
    t = pd.to_datetime(df['Date Time'], format='%d.%m.%Y %H:%M:%S', errors='coerce')
    a = df[cols].apply(pd.to_numeric, errors='coerce')
    a.insert(0, 't', t)
    a = a.dropna(subset=['t'])
    sec = ((a['t'] - pd.Timestamp('1970-01-01')) // pd.Timedelta(seconds=1)).to_numpy(np.int64)
    a = a.assign(sec=sec)
    a = a[a['sec'] % 600 == 0].drop_duplicates('sec').sort_values('sec')
    x = a[cols].to_numpy(np.float64)
    good = (np.isfinite(x).all(1) & (x[:, 0] >= 0) & (x[:, 0] < 100)
            & (x[:, 1] >= 0) & (x[:, 1] <= 110) & (x[:, 2] > 800) & (x[:, 2] < 1100))
    x, sec = x[good], a['sec'].to_numpy()[good]
    seg = np.concatenate([[0], np.cumsum(np.diff(sec) != 600)]).astype(np.int32)
    return x, sec, seg


def prepare(name):
    """Data for one dataset; see the module docstring."""
    base = 'rain' if name == 'rain_fresh' else name
    kw = DEFAULTS[base]
    d = load(base, **kw)
    P, F = kw['past_len'], kw['future_len']
    s = load_series(base)
    out = dict(name=name, P=P, F=F, v_scale=d['v_scale'], u_mean=d['u_mean'], u_std=d['u_std'],
               v_train=d['v_train'], v_bank=d['v_bank'], u_train=d['u_train'],
               n_u_channels=d['n_u_channels'])
    ref = torch.cat([d['v_train'], d['v_bank']]).abs().flatten().numpy()
    out['thr'] = torch.as_tensor(np.quantile(ref, [1 - p for p in TAIL_P]))

    if name != 'rain_fresh':
        x, time, seg = s['x'], s['time'], s['seg']
        f_test = np.searchsorted(time, d['t_test'].numpy())
        sel = _even(len(f_test), N_TEST)
        out.update(u_test=d['u_test'][sel], v_test=d['v_test'][sel], f_test=f_test[sel],
                   t_test=d['t_test'][sel].numpy(), range_test=d['range_test'])
        f_bk = np.searchsorted(time, d['t_bank'].numpy())
        sel_bk = _even(len(f_bk), N_TEST)                             # windows for fitting tail corrections
        out.update(f_fit=f_bk[sel_bk], v_fit=d['v_bank'][sel_bk])
        f_tr = np.searchsorted(time, d['t_train'].numpy())
        sel_tr = _even(len(f_tr), N_HYB)
        out.update(hyb_idx=torch.as_tensor(sel_tr), f_hyb=f_tr[sel_tr])
    else:
        x, time, seg = _live_rain_series()
        win = P + F
        starts = np.arange(0, len(x) - win + 1, kw['stride'])
        starts = starts[(seg[starts] == seg[starts + win - 1]) & (time[starts] >= FRESH_START.astype(np.int64))]
        xt = torch.as_tensor(x)
        st = torch.as_tensor(starts)[:, None]
        u = (xt[st + torch.arange(P)] - d['u_mean']) / d['u_std']
        out.update(u_test=u.transpose(1, 2).reshape(len(starts), -1),
                   v_test=xt[:, 0][st + torch.arange(P, win)] / d['v_scale'],
                   f_test=starts + P, t_test=time[starts + P],
                   range_test=(str(np.datetime64(int(time[starts[0]]), 's')), str(np.datetime64(int(time[starts[-1] + win - 1]), 's'))))
    out['series_v'] = x[:, 0] / d['v_scale']
    out['seg'] = seg
    # consistency: the past of the target cut from the series equals u's first P columns (in v units)
    chk = long_context(out, out['f_test'][:50], P)
    u_v = out['u_test'][:50, :P].double() * float(d['u_std'][0]) / d['v_scale'] + float(d['u_mean'][0]) / d['v_scale']
    assert torch.allclose(torch.as_tensor(chk), u_v, atol=1e-6), 'window bookkeeping is off'
    return out


def long_context(dd, f_idx, L):
    """(n, L) past of the target in v units ending just before f_idx; NaN outside the window's segment."""
    sv, seg = dd['series_v'], dd['seg']
    idx = np.asarray(f_idx)[:, None] + np.arange(-L, 0)[None, :]
    ok = idx >= 0
    idx_c = np.clip(idx, 0, len(sv) - 1)
    ok &= seg[idx_c] == seg[np.asarray(f_idx) - 1][:, None]
    return np.where(ok, sv[idx_c], np.nan)


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------

def crps_from_samples(S, y):
    """S (n, M, F) marginal samples (any dependence), y (n, F) -> (n, F) fair CRPS."""
    from evaluation.scoring import crps
    return crps(S.double(), y.double())


def es_from_samples(S, y):
    from evaluation.scoring import energy_score
    return energy_score(S.double(), y.double())


@torch.no_grad()
def bank_metrics(logits_fn, u, y, bank, thr, M=M_SAMPLES, chunk=100, seed=0):
    """Metrics of the bank forecast softmax(s(u, bank)) for test pasts u.

    logits_fn(u_chunk) -> (n, N) scores against the whole bank (None = climatology)."""
    g = torch.Generator().manual_seed(seed)
    bank = bank.double()
    exc = torch.stack([(bank.abs() > t) for t in thr], -1).double()          # (N, F, np)
    sq = (bank ** 2).mean(1)                                                 # (N,)
    out = {k: [] for k in ('crps', 'es', 'p_exc', 'm2', 'ess', 'wmax')}
    for s in range(0, u.shape[0], chunk):
        n = min(chunk, u.shape[0] - s)
        if logits_fn is None:
            w = torch.full((n, bank.shape[0]), 1.0 / bank.shape[0], dtype=torch.float64)
        else:
            w = torch.softmax(logits_fn(u[s:s + n]).double(), 1)
        idx = torch.multinomial(w, M, replacement=True, generator=g)
        S = bank[idx]                                                         # (n, M, F)
        yy = y[s:s + n].double()
        out['crps'].append(crps_from_samples(S, yy))
        out['es'].append(es_from_samples(S, yy))
        out['p_exc'].append(torch.einsum('nk,kfp->nfp', w, exc))
        out['m2'].append(w @ sq)
        out['ess'].append(1.0 / (w ** 2).sum(1))
        out['wmax'].append(w.max(1).values)
    return {k: torch.cat(v) for k, v in out.items()}


def quantile_metrics(Q, levels, y, thr, bank, n_samp=M_SAMPLES, seed=0):
    """Metrics of a per-step quantile forecast.

    Q (n, F, K) quantiles at ascending `levels` (K); the first n_samp levels must be
    the stratified grid (i + 0.5) / n_samp used as marginal samples; the rest are
    extra extreme levels used only for tail probabilities.
    The 16-step energy score needs a copula; three are reported:
      indep  independent steps, comon  comonotone (one level for all steps),
      schaake  the rank dependence of randomly drawn bank futures (Schaake shuffle)."""
    g = torch.Generator().manual_seed(seed)
    Q = torch.as_tensor(Q).double()
    levels = torch.as_tensor(levels).double()
    y = y.double()
    strat = torch.isclose(levels[:, None], (torch.arange(n_samp) + 0.5).double()[None, :] / n_samp).any(1)
    assert int(strat.sum()) == n_samp, 'stratified levels missing from the grid'
    Qs = Q[..., strat]                                                        # (n, F, M) sorted along M
    n, F, M = Qs.shape
    S = Qs.transpose(1, 2)                                                    # (n, M, F) comonotone paths
    out = {'crps': crps_from_samples(S, y), 'm2': (S ** 2).mean((1, 2))}
    es_c, es_i, es_s = [], [], []
    for s in range(0, n, 100):
        Sc = S[s:s + 100]
        yy = y[s:s + 100]
        nn_ = Sc.shape[0]
        es_c.append(es_from_samples(Sc, yy))
        perm = torch.argsort(torch.rand(nn_, M, F, generator=g), dim=1)
        es_i.append(es_from_samples(torch.gather(Sc, 1, perm), yy))
        ref = bank[torch.randint(0, bank.shape[0], (nn_, M), generator=g)].double()  # (n, M, F)
        # random tie-breaking: rain futures are mostly exact zeros
        rank = torch.argsort(torch.argsort(ref + 1e-9 * torch.rand(ref.shape, generator=g, dtype=torch.float64), dim=1), dim=1)
        es_s.append(es_from_samples(torch.gather(Sc, 1, rank), yy))
    out.update(es_comon=torch.cat(es_c), es_indep=torch.cat(es_i), es_schaake=torch.cat(es_s))
    # tail probabilities from the full quantile function (linear interpolation in level)
    pe = []
    for t in thr.tolist():
        up = _cdf(Q, levels, t)                       # P(v <= t)
        lo = _cdf(Q, levels, -t)                      # P(v <= -t)  (approximately P(v < -t))
        pe.append((1 - up) + lo)
    out['p_exc'] = torch.stack(pe, -1)
    return out


def _cdf(Q, levels, t):
    """P(v <= t) from quantiles Q (..., K) at levels (K,), linear interpolation, 0/1 beyond the grid."""
    below = (Q <= t).sum(-1)                          # number of quantiles <= t
    K = Q.shape[-1]
    i = below.clamp(1, K - 1)
    q0 = torch.gather(Q, -1, (i - 1)[..., None])[..., 0]
    q1 = torch.gather(Q, -1, i[..., None])[..., 0]
    l0, l1 = levels[i - 1], levels[i]
    frac = ((t - q0) / (q1 - q0).clamp_min(1e-12)).clamp(0, 1)
    F = l0 + frac * (l1 - l0)
    F = torch.where(below == 0, torch.zeros_like(F), F)
    F = torch.where(below == K, torch.ones_like(F), F)
    return F


def summarize(m, y, thr, clim=None):
    """Scalar summary of a metrics dict (and skill relative to a climatology metrics dict)."""
    y = y.double()
    real_exc = torch.stack([(y.abs() > t) for t in thr.tolist()], -1).double()    # (n, F, np)
    r2 = (y ** 2).mean(1)
    out = {'crps': m['crps'].mean().item(), 'crps_by_step': m['crps'].mean(0).tolist()}
    for k in ('es', 'es_comon', 'es_indep', 'es_schaake'):
        if k in m:
            out[k] = m[k].mean().item()
    pe = m['p_exc']
    for j, p in enumerate(TAIL_P):
        out[f'p_exc_mean_{p:g}'] = pe[..., j].mean().item()
        out[f'freq_test_{p:g}'] = real_exc[..., j].mean().item()
        out[f'n_exc_test_{p:g}'] = int(real_exc[..., j].sum().item())
        out[f'overforecast_vs_p_{p:g}'] = pe[..., j].mean().item() / p
        # log score of the binary event (Bernoulli), clamped probabilities
        q = pe[..., j].clamp(1e-6, 1 - 1e-6)
        out[f'event_logloss_{p:g}'] = -(real_exc[..., j] * q.log() + (1 - real_exc[..., j]) * (1 - q).log()).mean().item()
        out[f'event_brier_{p:g}'] = ((pe[..., j] - real_exc[..., j]) ** 2).mean().item()
    # size: Spearman correlation between forecast and realised mean square,
    # and the ratio of the forecast to the realised mean square
    from scipy.stats import spearmanr
    out['size_spearman'] = float(spearmanr(m['m2'].numpy(), r2.numpy()).statistic)
    out['size_ratio'] = (m['m2'].mean() / r2.mean()).item()
    if clim is not None:
        out['crps_skill_pct'] = 100 * (1 - out['crps'] / clim['crps'])
        for k in ('es', 'es_comon', 'es_indep', 'es_schaake'):
            if k in out:
                out[f'{k}_vs_clim_pct'] = 100 * (out[k] / clim['es'] - 1)
    return out


def size_bins(m2, y, past_ms, nb=10):
    """Bin test windows by past mean square (deciles): mean forecast vs realised future mean square."""
    r2 = (y.double() ** 2).mean(1)
    past_ms = torch.as_tensor(past_ms).double()
    qs = torch.quantile(past_ms, torch.linspace(0, 1, nb + 1, dtype=torch.float64))
    rows = []
    for b in range(nb):
        sel = (past_ms >= qs[b]) & ((past_ms < qs[b + 1]) if b < nb - 1 else (past_ms <= qs[b + 1]))
        if sel.sum() == 0:
            continue
        rows.append({'past_ms': past_ms[sel].mean().item(), 'realised': r2[sel].mean().item(),
                     'forecast': m2[sel].double().mean().item(), 'n': int(sel.sum())})
    return rows
