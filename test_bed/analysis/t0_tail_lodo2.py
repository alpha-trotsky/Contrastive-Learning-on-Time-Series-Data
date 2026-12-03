"""Leave-one-dataset-out (LODO) corrections to t0-gamma's quantiles, second version.

Every correction's parameters come ONLY from the bank-period windows of the OTHER two
series; the held-out series' test windows are scored against t0 as shipped.  All three
series are in v units (target / training RMS), so dimensionless parameters can move
between series.

Why a second version.  t0_tail_lodo normalised exceedances by t0's own spread
r = q_tau - q50.  After a dry rain past or a baseflow river past r is ~0 while the
outcome (a storm, a flash flood) is not, so z / r is huge, the pooled GPD MLE ran into
its xi = 3 bound, and the transferred tails were absurd.  The scale below has a second
term in a LONG-RUN scale that does not collapse when the context is quiet.

Notation.  K = t0's 21 knots (q0.01 .. q0.99) per window and step; q50 its median;
s_ctx = std of the context t0 sees; s_long = std of the last L_LONG = 8192 steps of the
target (history any user has; t0 does not see it at context 64 or 1024); both floored
at 0.01 (t0's own std floor).

Variants (each one a function of t0's knots, s_ctx, s_long):

  A  xi        t0's tail rule with power-law shape: beyond q0.99,
               Q(u) = q99 + s/xi [((1-u)/0.01)^-xi - 1], s = (q99 - q95)/log 5 (t0's slope).
               xi = 0 is t0.  One number, picked from a grid by the LODO criterion.
  B  gpd99     beyond q_tau (tau = 0.99, fixed in advance; 0.95 also reported)
     gpd95     Q(u) = q_tau + sig/xi [((1-u)/(1-tau))^-xi - 1],
               sig = kappa (q_tau - q50) + kappa0 s_long.
               (xi, kappa, kappa0) by maximum likelihood, pooled over the other two series
               (each series weighted equally; BTC contributes both tails).
  C  damp      hypothesis 2: shrink t0's spread when the context is louder than the long run:
               K' = q50 + (K - q50) m,  m = clip((s_ctx / s_long)^-gamma, 1/4, 4).
               gamma = 0 is t0.  One number, picked from a grid by the LODO criterion.
  C' shrink    C with m capped at 1 (only shrinks after loud contexts; added after the
               validation pass showed two-sided damping widening rain's dry-past forecasts,
               before any test score was computed).
  D  damp+gpd  C with the LODO gamma, then B (tau = 0.99) fitted on the other two
               series' damped knots.
  own_*        the same forms with parameters from the held-out series' own bank period
               (an in-domain reference that separates the cost of transfer from the
               cost of the form; not zero-shot).

LODO criterion (fixed before any result was seen): the mean over the scores
{CRPS, pinball q0.999 [and q0.001 for BTC], exceedance log loss p = 1e-2, 1e-3} of
log(score / score of t0 as shipped), on a series' bank-period windows; averaged over
the two non-held-out series; lowest wins.

Scores per test window (lower is better), paired with t0 as shipped, 95% moving-block
bootstrap intervals (blocks of 50 windows):
  crps           quantile decomposition over the 1000 stratified levels
  pinball_q      2 x pinball loss at level q
  logloss_p      log loss of the event |v_h| > t_p (t_p = (1-p) quantile of |v| on train+bank)
and the tail calibration mean P(|v_h| > t_p) / test frequency (1 = right).

Usage (from test_bed/; needs analysis.t0_knots first):
    python -m analysis.t0_tail_lodo2 --ctx 64
    python -m analysis.t0_tail_lodo2 --ctx 1024
"""
import argparse
import json
import math

import numpy as np
import torch

from analysis.t0_data import OUT, _cdf, long_context, prepare
from analysis.t0_tail_xi import build_xi
from analysis.t0_tailfix import _side, block_bootstrap, build, native_fit_quantiles, native_test_quantiles
from analysis.t0_zero_shot import NATIVE, levels
from analysis.t0_data import M_SAMPLES

SERIES = ('btc', 'rain', 'flow')
CLIP0 = {'btc': False, 'rain': True, 'flow': True}
L_LONG = 8192
FLOOR = 0.01
XI_GRID = (0.1, 0.2, 0.3, 0.5, 0.75, 1.0)
GAMMA_GRID = (-0.5, -0.25, 0.1, 0.2, 0.3, 0.5, 0.75)
SHRINK_GRID = (0.1, 0.2, 0.3, 0.5, 0.75, 1.0)
XI_BOUNDS = (-0.45, 3.0)
I50 = NATIVE.index(0.5)


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------

def _std(x):
    s = np.nanstd(x, 1)
    return torch.as_tensor(np.fmax(s, FLOOR), dtype=torch.float64)        # all-NaN rows -> floor


def bundle(dd, split, ctx, base):
    if split == 'fit':
        K = torch.as_tensor(native_fit_quantiles(dd, ctx, 1)).double()
        f, y = dd['f_fit'], dd['v_fit'].double()
    else:
        K = torch.as_tensor(native_test_quantiles(dd['name'], ctx)).double()
        f, y = dd['f_test'], dd['v_test'].double()
    return {'K': K, 'y': y, 's_ctx': _std(long_context(dd, f, ctx)), 's_long': _std(long_context(dd, f, L_LONG)),
            'thr': dd['thr'], 'clip0': CLIP0[base], 'two_sided': not CLIP0[base], 'name': dd['name']}


# ---------------------------------------------------------------------------
# corrections (all act on knots, then rebuild the full quantile function)
# ---------------------------------------------------------------------------

def damp(K, s_ctx, s_long, gamma, hi=4.0):
    if gamma == 0:
        return K
    m = (s_ctx / s_long).pow(-gamma).clamp(0.25, hi)[:, None, None]
    q50 = K[..., I50:I50 + 1]
    return q50 + (K - q50) * m


def gpd_tail(K, lv, pr, tau, s_long, clip0):
    Q = build(K, lv, 'shipped', None, clip0)
    lvt = torch.as_tensor(lv, dtype=torch.float64)
    xi = pr['xi']
    for upper in ((True,) if clip0 else (True, False)):
        q_t, r, _ = _side(K, torch.zeros_like(K[..., 0]), tau, upper)
        sig = pr['kappa'] * r + pr['kappa0'] * s_long[:, None]
        sel = (lvt > tau) if upper else (lvt < 1 - tau)
        t = ((1 - lvt[sel]) / (1 - tau)) if upper else (lvt[sel] / (1 - tau))
        g = (t ** (-xi) - 1) / xi if abs(xi) > 1e-6 else -torch.log(t)
        Q[..., sel] = q_t[..., None] + (1 if upper else -1) * sig[..., None] * g
    return Q.clamp_min(0) if clip0 else Q


def exceedances(b, tau, K=None):
    """(z, r, s_long) of the exceedances above q_tau (both tails if two-sided)."""
    K = b['K'] if K is None else K
    zs, rs, ss = [], [], []
    for upper in ((True,) if b['clip0'] else (True, False)):
        _, r, z = _side(K, b['y'], tau, upper)
        m = z > 0
        zs.append(z[m]); rs.append(r[m]); ss.append(b['s_long'][:, None].expand_as(z)[m])
    return torch.cat(zs), torch.cat(rs), torch.cat(ss)


def fit_gpd_pooled(groups):
    """MLE of (xi, kappa, kappa0), sig = kappa r + kappa0 s; each group's mean log-lik weighted equally."""
    p = torch.tensor([0.2, math.log(0.5), math.log(0.1)], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([p], max_iter=500, line_search_fn='strong_wolfe')

    def nll():
        xi = p[0].clamp(*XI_BOUNDS)
        tot = 0
        for z, r, s in groups:
            sig = p[1].exp() * r + p[2].exp() * s
            t = 1 + xi * z / sig
            ll = -sig.log() - (1 / xi + 1) * torch.log(t.clamp_min(1e-12))
            tot = tot - ll.mean() + 1e6 * (t <= 0).double().sum()
        return tot / len(groups)

    def closure():
        opt.zero_grad()
        loss = nll()
        loss.backward()
        return loss
    for _ in range(3):
        opt.step(closure)
    xi = float(p[0].detach().clamp(*XI_BOUNDS))
    return {'xi': xi, 'kappa': float(p[1].exp()), 'kappa0': float(p[2].exp()), 'nll': float(nll().detach()),
            'xi_at_bound': bool(min(abs(xi - XI_BOUNDS[0]), abs(xi - XI_BOUNDS[1])) < 1e-3),
            'n_exc': [int(g[0].numel()) for g in groups]}


# ---------------------------------------------------------------------------
# scores
# ---------------------------------------------------------------------------

def scores(b, make_Q, lv, chunk=500):
    """Per-window scores; make_Q(slice) -> quantiles (c, F, len(lv)) for those windows."""
    lvt = torch.as_tensor(lv, dtype=torch.float64)
    strat = torch.isclose(lvt[:, None], (torch.arange(M_SAMPLES) + 0.5).double()[None] / M_SAMPLES).any(1)
    tau_s = lvt[strat]
    jq = {q: int(torch.argmin((lvt - q).abs())) for q in (0.001, 0.999)}
    out = {k: [] for k in ('crps', 'pinball_0.999', 'pinball_0.001', 'logloss_0.01', 'logloss_0.001', 'pe_0.01', 'pe_0.001')}
    n = b['y'].shape[0]
    for s0 in range(0, n, chunk):
        sl = slice(s0, min(n, s0 + chunk))
        Q = make_Q(sl)
        y = b['y'][sl]
        e = y[..., None] - Q[..., strat]
        out['crps'].append((2 * torch.maximum(tau_s * e, (tau_s - 1) * e)).mean((-1, -2)))
        for q, j in jq.items():
            e = y - Q[..., j]
            out[f'pinball_{q:g}'].append((2 * torch.maximum(q * e, (q - 1) * e)).mean(1))
        for p, t in zip(('0.01', '0.001'), b['thr'].tolist()):
            pe = ((1 - _cdf(Q, lvt, t)) + _cdf(Q, lvt, -t))
            q_ = pe.clamp(1e-6, 1 - 1e-6)
            ex = (y.abs() > t).double()
            out[f'logloss_{p}'].append(-(ex * q_.log() + (1 - ex) * (1 - q_).log()).mean(1))
            out[f'pe_{p}'].append(pe.mean(1))
        del Q
    out = {k: torch.cat(v) for k, v in out.items()}
    if not b['two_sided']:
        del out['pinball_0.001']
    return out


def crit_keys(per):
    return [k for k in per if not k.startswith('pe_')]


def criterion(per, ship):
    ks = crit_keys(per)
    return sum(math.log(per[k].mean().item() / ship[k].mean().item()) for k in ks) / len(ks)


def calibration(per, b):
    return {p: per[f'pe_{p}'].mean().item() / max((b['y'].abs() > t).double().mean().item(), 1e-12)
            for p, t in zip(('0.01', '0.001'), b['thr'].tolist())}


def maker(b, lv, kind, **kw):
    K, sc, sl_ = b['K'], b['s_ctx'], b['s_long']
    if kind == 'shipped':
        return lambda s: build(K[s], lv, 'shipped', None, b['clip0'])
    if kind == 'xi':
        return lambda s: build_xi(K[s], lv, kw['xi'], b['clip0'])
    if kind == 'damp':
        return lambda s: build(damp(K[s], sc[s], sl_[s], kw['gamma']), lv, 'shipped', None, b['clip0'])
    if kind == 'shrink':
        return lambda s: build(damp(K[s], sc[s], sl_[s], kw['gamma'], hi=1.0), lv, 'shipped', None, b['clip0'])
    if kind == 'gpd':
        g = kw.get('gamma', 0.0)
        return lambda s: gpd_tail(damp(K[s], sc[s], sl_[s], g), lv, kw['pr'], kw['tau'], sl_[s], b['clip0'])
    raise ValueError(kind)


# ---------------------------------------------------------------------------

def run(ctx):
    lv = levels()
    dds = {s: prepare(s) for s in SERIES}
    dds['rain_fresh'] = prepare('rain_fresh')
    fit = {s: bundle(dds[s], 'fit', ctx, s) for s in SERIES}
    test = {s: bundle(dds[s], 'test', ctx, s) for s in SERIES}
    test['rain_fresh'] = bundle(dds['rain_fresh'], 'test', ctx, 'rain')

    # ---- validation (bank-period) criteria per series for the grid variants
    val = {}
    for s in SERIES:
        b = fit[s]
        ship = scores(b, maker(b, lv, 'shipped'), lv)
        val[s] = {'xi': {x: criterion(scores(b, maker(b, lv, 'xi', xi=x), lv), ship) for x in XI_GRID},
                  'damp': {g: criterion(scores(b, maker(b, lv, 'damp', gamma=g), lv), ship) for g in GAMMA_GRID},
                  'shrink': {g: criterion(scores(b, maker(b, lv, 'shrink', gamma=g), lv), ship) for g in SHRINK_GRID}}
        print(f'c{ctx} validation {s}: xi ' + ' '.join(f'{x}:{c:+.3f}' for x, c in val[s]['xi'].items())
              + ' | gamma ' + ' '.join(f'{g}:{c:+.3f}' for g, c in val[s]['damp'].items())
              + ' | shrink ' + ' '.join(f'{g}:{c:+.3f}' for g, c in val[s]['shrink'].items()), flush=True)

    res = {'ctx': ctx, 'L_long': L_LONG, 'validation_criterion': {s: {k: {str(a): c for a, c in v.items()} for k, v in d.items()}
                                                              for s, d in val.items()}, 'held_out': {}}
    for h in SERIES:
        others = [s for s in SERIES if s != h]
        pick = lambda kind: min(val[others[0]][kind], key=lambda a: val[others[0]][kind][a] + val[others[1]][kind][a])
        xi_l, g_l, gs_l = pick('xi'), pick('damp'), pick('shrink')
        xi_own = min(val[h]['xi'], key=val[h]['xi'].get)
        g_own = min(val[h]['damp'], key=val[h]['damp'].get)
        pr = {f'gpd{int(t * 100)}': fit_gpd_pooled([exceedances(fit[s], t) for s in others]) for t in (0.99, 0.95)}
        pr['own_gpd99'] = fit_gpd_pooled([exceedances(fit[h], 0.99)])
        damped = {s: damp(fit[s]['K'], fit[s]['s_ctx'], fit[s]['s_long'], g_l) for s in others}
        pr['damp+gpd99'] = fit_gpd_pooled([exceedances(fit[s], 0.99, damped[s]) for s in others])
        chosen = {'xi': xi_l, 'gamma': g_l, 'gamma_shrink': gs_l, 'own_best_xi': xi_own, 'own_best_gamma': g_own, 'gpd': pr}
        print(f'c{ctx} held out {h}: LODO xi={xi_l} (own {xi_own})  gamma={g_l} (own {g_own})  shrink gamma={gs_l}  '
              + '  '.join(f"{k}: xi {v['xi']:.2f} kappa {v['kappa']:.3f} kappa0 {v['kappa0']:.3f}{' AT BOUND' if v['xi_at_bound'] else ''}"
                          for k, v in pr.items()), flush=True)
        variants = {
            'A_xi': ('xi', {'xi': xi_l}),
            'B_gpd99': ('gpd', {'pr': pr['gpd99'], 'tau': 0.99}),
            'B_gpd95': ('gpd', {'pr': pr['gpd95'], 'tau': 0.95}),
            'C_damp': ('damp', {'gamma': g_l}),
            'C_shrink': ('shrink', {'gamma': gs_l}),
            'D_damp+gpd99': ('gpd', {'pr': pr['damp+gpd99'], 'tau': 0.99, 'gamma': g_l}),
            'own_xi': ('xi', {'xi': xi_own}),
            'own_damp': ('damp', {'gamma': g_own}),
            'own_gpd99': ('gpd', {'pr': pr['own_gpd99'], 'tau': 0.99}),
        }
        ev_all = {}
        for tset in [h] + (['rain_fresh'] if h == 'rain' else []):
            b = test[tset]
            ship = scores(b, maker(b, lv, 'shipped'), lv)
            ev = {'shipped': {k: v.mean().item() for k, v in ship.items() if not k.startswith('pe_')},
                  'calibration': {'shipped': calibration(ship, b)}, 'paired_vs_shipped': {}}
            for v, (kind, kw) in variants.items():
                per = scores(b, maker(b, lv, kind, **kw), lv)
                ev['calibration'][v] = calibration(per, b)
                ev['paired_vs_shipped'][v] = {k: block_bootstrap(per[k], ship[k]) for k in crit_keys(per)}
                print(f'  test {tset:10s} c{ctx} {v:13s} ' + '  '.join(
                    f'{k} {x[0]:+6.1f} [{x[1]:+6.1f},{x[2]:+6.1f}]' for k, x in ev['paired_vs_shipped'][v].items())
                    + '  calib ' + ' '.join(f'{c:.2f}' for c in ev['calibration'][v].values()), flush=True)
            print(f'  test {tset:10s} c{ctx} shipped calib ' + ' '.join(f'{c:.2f}' for c in ev['calibration']['shipped'].values()), flush=True)
            ev_all[tset] = ev
        res['held_out'][h] = {'chosen': chosen, 'eval': ev_all}
    json.dump(res, open(OUT / f't0lodo2_c{ctx}.json', 'w'), indent=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ctx', type=int, default=64)
    p.add_argument('--threads', type=int, default=4)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    run(a.ctx)


if __name__ == '__main__':
    main()
