"""GARCH(1,1)-t experiment for the universality section of notes/score_tails/main.tex.

Data: stationary GARCH(1,1) with standardised Student-t_n innovations,
    sigma_t^2 = omega + a v_{t-1}^2 + b sigma_{t-1}^2,   v_t = sigma_t eps_t.
The past is the state u_t = (v_{t-1}, sigma_{t-1}); the future is v_t.  Then v_t | u_t is a
scaled t_n (tail index n) while the marginal has the Kesten index alpha < n, so the exact
score has log-decay rate beta = n - alpha > 0 (Prop. on location-scale data).

Five scores are trained with the one-way InfoNCE loss and evaluated at the population level:
  cosine     kappa cos(f(u), g(v))                         saturating
  tanh       <f(u), tanh g(v)>                             saturating
  l2         -1/2 |f(u) - g(v)|^2                          coercive
  logtail    -b log(1+|v|) + <f(u), g(v/(1+|v|))>          log tail + compactified residual (Thm. local)
  tkernel    sum_k a_k log(sig(u)^2 + c_k (v - m(u))^2)     Student-t kernels (Thm. global)
             + gamma log(1+|v|) + rho(v/(1+|v|))
  tied       sum_k a_k log(sig(u)^2 + c_k (v - m(u))^2)     the same kernels, with the future-only part
             - log p_hat(v)                                fixed to a pre-fitted marginal density whose
                                                           tail is Pareto with a Hill-estimated index
  oracle     the exact log density ratio                   (no training; checks the evaluation)
  logquad    a log(sig(u)^2 + c (v - m(u))^2)              (diagnostic only)
             + (gamma/2) log(1 + c_v v^2)

Population evaluation (no bank): the model forecast is e^{s(u,v)} p_v(v) / Z(u) on a fine grid,
with p_v(v) = E[sigma^{-1} p_eps(v/sigma)] computed from the simulated stationary law of sigma
(histogram plus the Kesten power tail).  For each test past we report the over-forecast factor
rho_t(u) = nu^s(|v|>t | u) / mu(|v|>t | u) and KL(mu_{v|u} || nu^s_{v|u}).

Usage (from test_bed/):
  python -m analysis.garch_tail train --seeds 0 1 2
  python -m analysis.garch_tail figure
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import integrate, optimize, stats

N_DOF, A_G, B_G, OMEGA = 6.0, 0.08, 0.90, 0.02
EPS_SCALE = math.sqrt((N_DOF - 2) / N_DOF)          # unit-variance t_n
OUT = Path('results/garch_tail')
FIGS = Path('../notes/score_tails/figs')
MODELS = ['cosine', 'tanh', 'l2', 'logtail', 'tkernel', 'tied', 'oracle']
THRESH = [2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 30.0, 50.0]


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def simulate(T, seed, burn=10_000):
    rng = np.random.default_rng(seed)
    eps = EPS_SCALE * rng.standard_t(N_DOF, size=T + burn)
    v = np.empty(T + burn)
    s = np.empty(T + burn)
    s2 = OMEGA / (1 - A_G - B_G)
    for t in range(T + burn):
        st = math.sqrt(s2)
        s[t] = st
        v[t] = st * eps[t]
        s2 = OMEGA + A_G * v[t] * v[t] + B_G * s2
    return v[burn:], s[burn:]


def pairs(v, s):
    """u_t = (v_{t-1}, sigma_{t-1}), future v_t, true conditional scale sigma_t."""
    return np.stack([v[:-1], s[:-1]], 1), v[1:], s[1:]


def kesten_alpha():
    def EA(k):
        f = lambda y: 2 * (A_G * (EPS_SCALE * np.exp(y)) ** 2 + B_G) ** k * stats.t.pdf(np.exp(y), N_DOF) * np.exp(y)
        return integrate.quad(f, -30, 60, limit=1000, points=[0.0, 5.0])[0]
    return 2 * optimize.brentq(lambda k: EA(k) - 1.0, 1e-3, N_DOF / 2 - 1e-6)


# ---------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------
def mlp(i, o, h=64, depth=2, skip=False):
    layers, d = [], i
    for _ in range(depth):
        layers += [nn.Linear(d, h), nn.GELU()]
        d = h
    layers.append(nn.Linear(d, o))
    net = nn.Sequential(*layers)
    if not skip:
        return net

    class Skip(nn.Module):
        def __init__(self):
            super().__init__()
            self.net, self.lin = net, nn.Linear(i, o, bias=False)

        def forward(self, x):
            return self.net(x) + self.lin(x)
    return Skip()


class MarginalFit(nn.Module):
    """Semi-parametric marginal density of the future, fitted once on the training futures:
    a Gaussian KDE of asinh(v) (symmetrised) for |v| <= v0, and a Pareto tail with the Hill index
    from the top k order statistics of |v| beyond v0 = |v|_(k+1).  Used as a fixed, non-trainable
    future-only term by the 'tied' score."""

    def __init__(self, V, k=None, n_kde=200_000, seed=0, ny=4000):
        super().__init__()
        k = k or int(math.sqrt(len(V)))                                    # the k = sqrt(N) rule, fixed in advance
        self.k = k
        a = np.sort(np.abs(V))[::-1]
        v0 = a[k]
        self.alpha = float(1.0 / np.mean(np.log(a[:k] / v0)))
        rng = np.random.default_rng(seed)
        y = np.arcsinh(rng.choice(V, n_kde, replace=False))
        kde = stats.gaussian_kde(np.concatenate([y, -y]))
        yg = np.linspace(0.0, np.arcsinh(v0), ny)
        log_pv = np.log(kde(yg)) - 0.5 * np.log1p(np.sinh(yg) ** 2)
        log_tail0 = math.log(0.5 * k / len(V) * self.alpha / v0)          # Pareto density at |v| = v0+
        self.jump = float(log_tail0 - log_pv[-1])
        self.v0 = float(v0)
        self.register_buffer('yg', torch.tensor(yg, dtype=torch.float32))
        self.register_buffer('lg', torch.tensor(log_pv, dtype=torch.float32))
        self.log_tail0 = log_tail0

    def forward(self, V):
        y = torch.asinh(V.abs())
        h = self.yg[1] - self.yg[0]
        pos = (y / h).clamp(max=len(self.yg) - 1)
        i = pos.floor().long().clamp(max=len(self.yg) - 2)
        w = pos - i
        body = (1 - w) * self.lg[i] + w * self.lg[i + 1]
        tail = self.log_tail0 - (self.alpha + 1) * torch.log(V.abs().clamp(min=self.v0) / self.v0)
        return torch.where(V.abs() <= self.v0, body, tail)


def compact(x):
    """Radial compactification x -> x / (1 + |x|) (rows)."""
    return x / (1 + x.norm(dim=-1, keepdim=True))


class Score(nn.Module):
    def __init__(self, kind, u_mean, u_std, dz=16, marginal=None):
        super().__init__()
        self.kind = kind
        self.marginal = marginal
        self.register_buffer('u_mean', torch.as_tensor(u_mean, dtype=torch.float32))
        self.register_buffer('u_std', torch.as_tensor(u_std, dtype=torch.float32))
        if kind in ('tkernel', 'logquad', 'tied'):
            self.past = mlp(2, 3)                                   # on the compactified past
            if kind in ('tkernel', 'tied'):
                self.log_c = nn.Parameter(torch.log(torch.tensor([0.25, 2.0])))
                self.a = nn.Parameter(torch.tensor([-1.5, -1.5]))
                self.rho = mlp(1, 1, h=32)
            else:
                self.log_c = nn.Parameter(torch.log(torch.tensor([1.0])))
                self.a = nn.Parameter(torch.tensor([-3.0]))
                self.log_cv = nn.Parameter(torch.zeros(()))
            self.gamma = nn.Parameter(torch.zeros(()))
        else:
            self.f = mlp(2, dz, skip=True)
            raw = kind in ('cosine', 'tanh', 'l2')
            self.g = mlp(1, dz, skip=raw)
            if kind == 'cosine':
                self.log_kappa = nn.Parameter(torch.tensor(math.log(10.0)))
            if kind == 'logtail':
                self.b = nn.Parameter(torch.zeros(()))

    def z(self, U):
        return (U - self.u_mean) / self.u_std

    def pair(self, U, V):
        """Score matrix s(u_i, v_j), U: [B,2], V: [M] -> [B,M]."""
        Z = self.z(U)
        Vc = V[:, None]
        if self.kind in ('tkernel', 'logquad', 'tied'):
            w = 1 + Z.norm(dim=1)
            o = self.past(compact(Z))
            m = w * o[:, 0]
            sig = w * F.softplus(o[:, 1]) + 1e-3
            c = self.log_c.exp()
            d2 = (V[None, :] - m[:, None]) ** 2
            S = sum(self.a[k] * torch.log(sig[:, None] ** 2 + c[k] * d2) for k in range(len(c)))
            if self.kind == 'tied':
                return S - self.marginal(V)[None, :]
            if self.kind == 'logquad':
                return S + 0.5 * self.gamma * torch.log1p(self.log_cv.exp() * V ** 2)[None, :]
            return S + self.gamma * torch.log1p(V.abs())[None, :] + self.rho(compact(Vc))[:, 0][None, :]
        f = self.f(Z)
        if self.kind == 'logtail':
            return -self.b * torch.log1p(V.abs())[None, :] + f @ self.g(compact(Vc)).T
        g = self.g(Vc)
        if self.kind == 'cosine':
            return self.log_kappa.exp() * F.normalize(f, dim=1) @ F.normalize(g, dim=1).T
        if self.kind == 'tanh':
            return f @ torch.tanh(g).T
        if self.kind == 'l2':
            return -0.5 * torch.cdist(f, g) ** 2
        raise ValueError(self.kind)

    def beta(self):
        """Log-decay rate of the score along |v| -> infinity, where it is a parameter."""
        if self.kind == 'tied':
            return float(-(2 * self.a.sum()).detach()) - (self.marginal.alpha + 1)
        if self.kind in ('tkernel', 'logquad'):
            return float(-(2 * self.a.sum() + self.gamma).detach())
        if self.kind == 'logtail':
            return float(self.b.detach())
        return float('nan')


SCALARS = ('a', 'log_c', 'gamma', 'b', 'log_cv', 'log_kappa')


def train(kind, U, V, seed, steps=6000, batch=1024, lr=2e-3, lr_scalar=2e-2, negatives=0, marginal=None):
    """One-way InfoNCE.  The scalar tail parameters get their own, larger learning rate."""
    torch.manual_seed(seed)
    model = Score(kind, U.mean(0), U.std(0), marginal=marginal)
    named = list(model.named_parameters())
    scal = [p for n, p in named if n in SCALARS]
    rest = [p for n, p in named if n not in SCALARS]
    opt = torch.optim.Adam([{'params': rest, 'lr': lr}, {'params': scal, 'lr': lr_scalar}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    Ut, Vt = torch.as_tensor(U, dtype=torch.float32), torch.as_tensor(V, dtype=torch.float32)
    g = torch.Generator().manual_seed(seed)
    labels = torch.arange(batch)
    for step in range(steps):
        idx = torch.randint(0, len(Ut), (batch,), generator=g)
        Vb = Vt[idx]
        if negatives:                                          # extra futures from the marginal
            Vb = torch.cat([Vb, Vt[torch.randint(0, len(Vt), (negatives,), generator=g)]])
        S = model.pair(Ut[idx], Vb)
        loss = F.cross_entropy(S, labels)                      # one-way InfoNCE
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        sched.step()
    return model, float(loss.detach())


# ---------------------------------------------------------------------------
# population evaluation
# ---------------------------------------------------------------------------
def v_grid(vmax=5000.0, n=40_001, h=0.05):
    x = np.linspace(-np.arcsinh(vmax / h), np.arcsinh(vmax / h), n)
    return h * np.sinh(x)


def log_eps_pdf(y):
    return stats.t.logpdf(y / EPS_SCALE, N_DOF) - math.log(EPS_SCALE)


def log_marginal(vg, sig, alpha, q_hi=0.999, nbins=800):
    """log p_v on the grid: histogram of the stationary sigma, with its Kesten tail
    P(sigma > s) = P(sigma > s_hi) (s / s_hi)^-alpha continued analytically beyond s_hi."""
    s_hi = np.quantile(sig, q_hi)
    body = sig[sig <= s_hi]
    edges = np.geomspace(body.min(), s_hi, nbins + 1)
    cnt, _ = np.histogram(body, edges)
    mids = np.sqrt(edges[1:] * edges[:-1])
    w_body = cnt / len(sig)
    tail_edges = s_hi * np.geomspace(1, 1e6, 601)
    tail_mass = (1 - q_hi) * ((tail_edges[:-1] / s_hi) ** -alpha - (tail_edges[1:] / s_hi) ** -alpha)
    s_all = np.concatenate([mids, np.sqrt(tail_edges[1:] * tail_edges[:-1])])
    w_all = np.concatenate([w_body, tail_mass])
    w_all = w_all / w_all.sum()
    out = np.empty_like(vg)
    for i in range(0, len(vg), 2000):
        y = vg[i:i + 2000, None] / s_all[None, :]
        lg = log_eps_pdf(y) - np.log(s_all)[None, :] + np.log(w_all + 1e-300)[None, :]
        m = lg.max(1, keepdims=True)
        out[i:i + 2000] = (m + np.log(np.exp(lg - m).sum(1, keepdims=True)))[:, 0]
    return out


def log_trapz_tails(lw, vg, thresholds):
    """Normalised tail masses nu(|v|>t) from log-weights on the grid, in log space."""
    dv = np.diff(vg)
    mid = np.logaddexp(lw[:, 1:], lw[:, :-1]) - math.log(2) + np.log(dv)[None, :]   # log trapezoid cells
    m = mid.max(1, keepdims=True)
    cells = np.exp(mid - m)
    logZ = m[:, 0] + np.log(cells.sum(1))
    vm = 0.5 * (vg[1:] + vg[:-1])
    tails = np.stack([m[:, 0] + np.log((cells * (np.abs(vm) > t)[None, :]).sum(1) + 1e-300) - logZ
                      for t in thresholds], 1)
    return logZ, tails, mid - logZ[:, None]


def log_cond(sig_e, v):
    sc = (EPS_SCALE * sig_e)[:, None]
    return stats.t.logpdf(v[None, :] / sc, N_DOF) - np.log(sc)


def evaluate(model, Ue, sig_e, vg, logpv):
    if model == 'oracle':                                   # the exact score: s + log p_v = log p(v | u)
        lw = log_cond(sig_e, vg)
    else:
        with torch.no_grad():
            S = np.concatenate([model.pair(torch.as_tensor(Ue[i:i + 50], dtype=torch.float32),
                                           torch.as_tensor(vg, dtype=torch.float32)).double().numpy()
                                for i in range(0, len(Ue), 50)])
        lw = S + logpv[None, :]
    logZ, log_tail_model, log_cells = log_trapz_tails(lw, vg, THRESH)
    sc = (EPS_SCALE * sig_e)[:, None]
    log_tail_true = np.log(2) + stats.t.logsf(np.array(THRESH)[None, :] / sc, N_DOF)
    # KL(true || model) by the trapezoid rule on the same cells
    vm = 0.5 * (vg[1:] + vg[:-1])
    dv = np.diff(vg)
    lp = log_cond(sig_e, vm)
    lq = log_cells - np.log(dv)[None, :]
    kl = (np.exp(lp) * (lp - lq) * dv[None, :]).sum(1)
    return {'log_rho': (log_tail_model - log_tail_true).tolist(), 'kl': kl.tolist()}


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------
def cmd_train(args):
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    alpha = kesten_alpha()
    v, s = simulate(args.T, seed=12345)                       # reference series for the population marginal
    ve, se = simulate(200_000, seed=999)                      # held-out pasts for evaluation
    Ue, _, sig_e = pairs(ve, se)
    rng = np.random.default_rng(0)
    pick = rng.choice(len(Ue), args.n_eval, replace=False)
    Ue, sig_e = Ue[pick], sig_e[pick]
    vg = v_grid()
    logpv = log_marginal(vg, s, alpha)
    # sanity check of p_v against the empirical tail of the simulated series
    _, tails_pv, _ = log_trapz_tails(logpv[None, :], vg, THRESH)
    emp = [float(np.mean(np.abs(v) > t)) for t in THRESH]
    check = {'thresholds': THRESH, 'p_v_tail': np.exp(tails_pv[0]).tolist(), 'empirical_tail': emp}
    print('alpha =', round(alpha, 3), ' marginal tail check:',
          [f'{a:.2e}/{b:.2e}' for a, b in zip(check['p_v_tail'], emp)], flush=True)
    res = {'negatives': args.negatives, 'steps': args.steps, 'alpha': alpha, 'n': N_DOF, 'beta_true': N_DOF - alpha, 'thresholds': THRESH,
           'sigma_eval': sig_e.tolist(), 'marginal_check': check, 'n_train': args.T - 1, 'hill': {}, 'train_counts': {}, 'runs': {}}
    for seed in args.seeds:
        vt, st = simulate(args.T, seed=1000 + seed)            # a fresh training series per seed
        U, V, _ = pairs(vt, st)
        marg = MarginalFit(V)
        res['hill'][str(seed)] = {'alpha': marg.alpha, 'k': marg.k, 'v0': marg.v0, 'jump': marg.jump}
        res['train_counts'][str(seed)] = [int(np.sum(np.abs(V) > t)) for t in THRESH]
        print(f'seed {seed}: Hill alpha {marg.alpha:.3f} (k={marg.k}), v0 {marg.v0:.2f}, '
              f'log-density jump at v0 {marg.jump:+.3f}, counts above t {res["train_counts"][str(seed)]}', flush=True)
        for kind in args.models:
            t0 = time.time()
            if kind == 'oracle':
                if seed != args.seeds[0]:
                    continue
                ev = evaluate('oracle', Ue, sig_e, vg, logpv)
                ev.update({'beta': N_DOF - alpha, 'train_loss': float('nan'), 'seconds': time.time() - t0})
            else:
                model, last = train(kind, U, V, seed, steps=args.steps, negatives=args.negatives, marginal=marg)
                ev = evaluate(model, Ue, sig_e, vg, logpv)
                ev.update({'beta': model.beta(), 'train_loss': last, 'seconds': time.time() - t0,
                           'params': {n: p.detach().tolist() for n, p in model.named_parameters() if n in SCALARS}})
            res['runs'][f'{kind}_s{seed}'] = ev
            med = np.exp(np.median(np.array(ev['log_rho']), 0))
            print(f'{kind:8s} seed {seed}: loss {ev["train_loss"]:.3f}  KL {np.mean(ev["kl"]):.4f}  beta {ev["beta"]:.2f}  '
                  f'median rho_t {np.array2string(med, precision=2)}  ({time.time() - t0:.0f}s)', flush=True)
            (OUT / args.out).write_text(json.dumps(res))


NAMES = {'cosine': 'normalized cosine', 'tanh': r'$\tanh$ inner product', 'l2': r'$L^2$',
         'logtail': 'log tail + residual', 'tkernel': r'$t$ kernels + residual',
         'tied': r'$t$ kernels, tied tail', 'oracle': 'exact score'}


def _seed_curves(res, kind):
    """Median over pasts of log rho_t, one row per seed."""
    return np.array([np.median(np.array(r['log_rho']), 0) for k, r in res['runs'].items() if k.startswith(kind + '_')])


def cmd_figure(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from analysis.paper_assets import C, MUTED, INK, GRID  # noqa: F401  (shared style and rcParams)
    res = json.loads((OUT / 'results.json').read_text())
    T = np.array(res['thresholds'])
    # categorical order validated with the dataviz palette checker (light surface)
    style = {'cosine': (C['orange'], 'o'), 'tanh': (C['violet'], 's'), 'l2': (C['green'], 'v'),
             'logtail': (C['magenta'], 'D'), 'tkernel': (C['yellow'], '^'), 'tied': (C['blue'], 'o')}
    fig, ax = plt.subplots(figsize=(4.6, 3.2), constrained_layout=True)
    counts = np.array(list(res['train_counts'].values())).mean(0)
    t_sparse = T[np.argmax(counts < 10)]                    # fewer than 10 training futures beyond t
    ax.axvspan(t_sparse, T[-1] * 1.15, color=GRID, alpha=0.6, lw=0, zorder=0)
    ax.text(t_sparse * 1.05, 60, 'fewer than 10\ntraining futures\nbeyond $t$', fontsize=6.5, color=MUTED, va='top')
    ax.axhline(1.0, color=INK, lw=0.8, zorder=1)
    ax.text(T[0], 1.12, 'exact score', fontsize=6.5, color=INK, va='bottom')
    sat = np.exp(np.mean([_seed_curves(res, k).mean(0) for k in ('cosine', 'tanh')], 0))
    i0 = list(T).index(12.0)
    ref = sat[i0] * (T / T[i0]) ** res['beta_true']
    m = T >= 5
    ax.plot(T[m], ref[m], color=MUTED, lw=0.9, ls='--', zorder=1)
    ax.text(T[-2], ref[-2] * 1.6, rf'slope $n-\alpha={res["beta_true"]:.2f}$', fontsize=6.5, color=MUTED, ha='right')
    for kind, (col, mk) in style.items():
        cur = _seed_curves(res, kind)
        if not len(cur):
            continue
        y = np.exp(cur.mean(0))
        ax.plot(T, np.clip(y, 1e-4, 1e4), color=col, marker=mk, ms=3.5, lw=1.4, label=NAMES[kind], zorder=3)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(T[0] / 1.15, T[-1] * 1.15)
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    ax.xaxis.set_major_locator(FixedLocator(T))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:g}'))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(1e-3, 1e2)
    ax.set_xlabel(r'threshold $t$')
    ax.set_ylabel(r'over-forecast factor $\varrho_t(u)$')
    ax.legend(loc='lower left', fontsize=6.5, frameon=False, ncol=2)
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / 'garch_tail.pdf')
    fig.savefig(OUT / 'garch_tail.png', dpi=200)
    plt.close(fig)


def cmd_table(args):
    res = json.loads((OUT / 'results.json').read_text())
    T = res['thresholds']
    cols = [T.index(t) for t in (5.0, 12.0, 30.0)]
    print('alpha %.3f  beta_true %.3f  Hill per seed %s  train counts %s' % (
        res['alpha'], res['beta_true'], {k: round(v['alpha'], 2) for k, v in res['hill'].items()}, res['train_counts']))
    for kind in MODELS:
        runs = [r for k, r in res['runs'].items() if k.startswith(kind + '_')]
        if not runs:
            continue
        kl = np.array([np.mean(r['kl']) for r in runs])
        cur = _seed_curves(res, kind)                           # log of the median over pasts, per seed
        beta = np.array([r['beta'] for r in runs])
        extra = ''
        if kind in ('tkernel', 'tied'):
            ex = np.array([-2 * sum(r['params']['a']) for r in runs])
            extra = '  kernel exponent -2 sum a = %.2f +- %.2f (truth %.0f)' % (ex.mean(), ex.std(), N_DOF + 1)
        if kind == 'tkernel':
            extra += '  gamma %.2f' % np.mean([r['params']['gamma'] for r in runs])
        rho = ' & '.join('%.3g' % np.exp(cur[:, c].mean()) for c in cols)   # geometric mean over seeds, as in the figure
        print(f'{NAMES[kind]:28s} & {kl.mean():.1e} & {rho} & '
              + ('--' if np.isnan(beta).all() else f'{np.nanmean(beta):.2f} \\pm {np.nanstd(beta):.2f}') + f' \\\\   {extra}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    t = sub.add_parser('train')
    t.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    t.add_argument('--models', nargs='+', default=MODELS)
    t.add_argument('--steps', type=int, default=6000)
    t.add_argument('--T', type=int, default=2_000_000)
    t.add_argument('--n_eval', type=int, default=300)
    t.add_argument('--negatives', type=int, default=0)
    t.add_argument('--out', default='results.json')
    sub.add_parser('figure')
    sub.add_parser('table')
    a = p.parse_args()
    {'train': cmd_train, 'figure': cmd_figure, 'table': cmd_table}[a.cmd](a)
