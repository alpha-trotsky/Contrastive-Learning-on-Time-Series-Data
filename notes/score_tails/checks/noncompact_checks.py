"""Numerical checks for notes/score_tails/noncompact_extension.md.

Run:  python3 notes/score_tails/checks/noncompact_checks.py
Each check prints the quantity that the note claims, so the claim can be read off.
"""
import numpy as np
from scipy import integrate, optimize, special, stats

np.set_printoptions(precision=4, suppress=True)


def logt1(x, n, scale=1.0):
    """log density of a 1-d Student-t with n dof and scale."""
    return stats.t.logpdf(x, df=n, scale=scale)


# ---------------------------------------------------------------------------
# Check 1: bounded past forces beta = 0 (Prop. 4, mass balance).
# Bivariate t, nu = 3, corr rho. Full problem: log r + log|v| -> const (beta = d_u = 1).
# Past restricted to |u| <= R: log r_R levels off (beta = 0).
# ---------------------------------------------------------------------------
def check_bounded_past(nu=3.0, rho=0.6, R=2.0, u0=0.5):
    print("\n[1] bounded past forces beta = 0")
    S = np.array([[1.0, rho], [rho, 1.0]])
    Si = np.linalg.inv(S)
    d = 2

    def logjoint(u, v):
        q = Si[0, 0] * u * u + 2 * Si[0, 1] * u * v + Si[1, 1] * v * v
        c = special.gammaln((nu + d) / 2) - special.gammaln(nu / 2) - np.log(nu * np.pi) - 0.5 * np.log(np.linalg.det(S))
        return c - (nu + d) / 2 * np.log1p(q / nu)

    logpu = lambda u: logt1(u, nu)
    logpv = lambda v: logt1(v, nu)
    PR = stats.t.cdf(R, nu) - stats.t.cdf(-R, nu)

    def logpR(v):  # marginal of v when the past is restricted to |u| <= R
        val, _ = integrate.quad(lambda u: np.exp(logjoint(u, v) - logjoint(0.0, v)), -R, R, limit=200)
        return logjoint(0.0, v) + np.log(val) - np.log(PR)

    print("   v        log r(u0,v)+log v   log r_R(u0,v)")
    for v in [1e1, 1e2, 1e3, 1e4, 1e5]:
        cond = logjoint(u0, v) - logpu(u0)
        full = cond - logpv(v)
        restr = cond - logpR(v)
        print(f"   {v:8.0e}   {full + np.log(v):12.4f}        {restr:12.4f}")
    # [1b] growth of M(u) = osc_v [log r(u,v) + d_u log(1+|v|)] for the unrestricted t
    vs = np.concatenate([-np.logspace(8, -3, 4000), np.logspace(-3, 8, 4000)])
    print("   [1b] M(u) = osc_v[log r + log(1+|v|)] for the full bivariate t:")
    for u in [1.0, 1e1, 1e2, 1e3, 1e4]:
        g = logjoint(u, vs) - logpu(u) - logpv(vs) + np.log1p(np.abs(vs))
        print(f"        u={u:8.0e}: M(u)={g.max() - g.min():8.3f},  M(u)/log(1+u)={(g.max() - g.min()) / np.log1p(u):6.3f}")


# ---------------------------------------------------------------------------
# Check 2: location-scale model v = sigma(u) * eps, sigma ~ Pareto(alpha) on [1, inf),
# eps ~ t_n. Claim: marginal density index = min(n, alpha) + 1, so the log-decay rate of
# log r is beta = (n - alpha)_+ .
# ---------------------------------------------------------------------------
def check_location_scale(pairs=((6.0, 3.0), (3.0, 6.0))):
    print("\n[2] location-scale: beta = (n - alpha)_+")
    for n, alpha in pairs:
        def logpv(v):
            # p(v) = int_1^inf alpha s^{-alpha-1} s^{-1} p_eps(v/s) ds, substitute s = e^y
            # sigma-density alpha s^{-alpha-1} ds = alpha e^{-alpha y} dy, times s^{-1} p_eps(v/s)
            f = lambda y: np.exp(np.log(alpha) - alpha * y - y + logt1(v * np.exp(-y), n))
            val, _ = integrate.quad(f, 0, np.log(v) + 60, limit=400, points=[np.log(v)])
            return np.log(val)
        vs = np.array([1e3, 1e4, 1e5, 1e6])
        lp = np.array([logpv(v) for v in vs])
        slope_marg = np.diff(lp) / np.diff(np.log(vs))
        # conditional at sigma(u)=2: log p(v|u) slope = -(n+1)
        lc = np.array([logt1(v / 2.0, n) - np.log(2.0) for v in vs])
        slope_r = np.diff(lc - lp) / np.diff(np.log(vs))
        print(f"   n={n}, alpha={alpha}: marginal density slope {slope_marg[-1]:.3f} "
              f"(claim {-(min(n, alpha) + 1):.1f}); slope of log r {slope_r[-1]:.3f} "
              f"(claim beta = {max(n - alpha, 0):.1f})")


# ---------------------------------------------------------------------------
# Check 3: GARCH(1,1) with standardised t_n innovations.
# Kesten exponent kappa solves E(a eps^2 + b)^kappa = 1; tail index of sigma is alpha = 2 kappa.
# Claim: kappa < n/2 always, so beta = n - alpha > 0.  Plus a Hill-estimator check.
# ---------------------------------------------------------------------------
def check_garch(a=0.08, b=0.90, n=6.0, omega=0.02, T=3_000_000, seed=0):
    print("\n[3] GARCH(1,1)-t: Kesten exponent and beta = n - alpha")
    scale = np.sqrt((n - 2) / n)  # unit-variance t

    def EA(k):
        # E(a eps^2 + b)^k with eps = scale * T, T ~ t_n symmetric; substitute |T| = e^y
        f = lambda y: 2 * (a * (scale * np.exp(y)) ** 2 + b) ** k * stats.t.pdf(np.exp(y), n) * np.exp(y)
        val, _ = integrate.quad(f, -30, 60, limit=1000, points=[0.0, 5.0])
        return val

    kappa = optimize.brentq(lambda k: EA(k) - 1.0, 1e-3, n / 2 - 1e-6)
    alpha = 2 * kappa
    print(f"   a={a}, b={b}, n={n}: kappa={kappa:.3f}, alpha=2kappa={alpha:.3f} < n; beta=n-alpha={n - alpha:.3f}")
    rng = np.random.default_rng(seed)
    eps = scale * rng.standard_t(n, size=T)
    s2 = omega / (1 - a - b)
    v = np.empty(T)
    for t in range(T):  # plain loop; ~ seconds
        v[t] = np.sqrt(s2) * eps[t]
        s2 = omega + a * v[t] ** 2 + b * s2
    x = np.sort(np.abs(v[10_000:]))[::-1]
    for k in [2000, 5000, 20000]:
        hill = 1.0 / np.mean(np.log(x[:k] / x[k]))
        print(f"   Hill estimate of marginal index, top k={k}: {hill:.2f}")


# ---------------------------------------------------------------------------
# Check 4: lognormal stochastic volatility with oracle past u = h_{t-1}.
# Claim: log r(u, e^L) / L^2 -> -(1/(2 s_eta^2) - 1/(2 s^2)), i.e. not log-regular.
# ---------------------------------------------------------------------------
def check_sv(phi=0.95, s_eta=0.25, u0=0.0):
    print("\n[4] lognormal SV: log r ~ -a (log|v|)^2")
    s = s_eta / np.sqrt(1 - phi ** 2)
    a_claim = 1 / (2 * s_eta ** 2) - 1 / (2 * s ** 2)
    hgrid = np.linspace(-40, 260, 1_000_001)
    dh = hgrid[1] - hgrid[0]

    def logmix(L, mu, sd):
        # log int N(e^L; 0, e^{2h}) N(h; mu, sd^2) dh
        lg = -0.5 * np.log(2 * np.pi) - hgrid - 0.5 * np.exp(2 * (L - hgrid)) \
             - 0.5 * np.log(2 * np.pi * sd ** 2) - (hgrid - mu) ** 2 / (2 * sd ** 2)
        m = lg.max()
        return m + np.log(np.exp(lg - m).sum() * dh)

    print(f"   claim a = {a_claim:.3f}")
    print("   L=log|v|   log r       log r / L^2   log r + 5 L (any fixed beta fails)")
    for L in [2, 5, 10, 20, 40]:
        lr = logmix(L, phi * u0, s_eta) - logmix(L, 0.0, s)
        print(f"   {L:6.1f}   {lr:10.2f}   {lr / L ** 2:10.4f}    {lr + 5 * L:10.2f}")
    # Laplace heuristic: log r = -a L^2 + a L log L + O(L). Fit the divergent features
    # {L^2, L log L, L, (log L)^2, log L, 1} on L in [10, 100] and test on [100, 200].
    Ls = np.linspace(10, 200, 77)
    lr = np.array([logmix(L, phi * u0, s_eta) - logmix(L, 0.0, s) for L in Ls])
    feats = lambda L: np.column_stack([L ** 2, L * np.log(L), L, np.log(L) ** 2, np.log(L), np.ones_like(L)])
    fit = Ls <= 100
    coef, *_ = np.linalg.lstsq(feats(Ls[fit]), lr[fit], rcond=None)
    print(f"   fitted coef of L^2: {coef[0]:.3f} (claim {-a_claim:.3f}); of L log L: {coef[1]:.3f} (claim {a_claim:.3f})")
    # cross term: log r(u1) - log r(u0) should be (phi (u1-u0) / s_eta^2) L + O(log L)
    lr1 = np.array([logmix(L, phi * (u0 + 1.0), s_eta) - logmix(L, 0.0, s) for L in Ls])
    c2, *_ = np.linalg.lstsq(np.column_stack([Ls, np.log(Ls), np.ones_like(Ls)]), lr1 - lr, rcond=None)
    print(f"   u -> u+1 changes log r by {c2[0]:.3f} L + {c2[1]:.3f} log L + const "
          f"(claim slope phi/s_eta^2 = {phi / s_eta ** 2:.3f}): a two-tower cross term u * log|v|")
    print(f"   max |residual| on held-out L in [100,200]: {np.max(np.abs(feats(Ls[~fit]) @ coef - lr[~fit])):.3f}"
          f"  (log r there is of size {np.max(np.abs(lr)):.0f})")


# ---------------------------------------------------------------------------
# Check 5: Lemma (mixtures of Student-t kernels). Generator of a two-scale t mixture,
# F(x) = log(0.5 t_3-density(x) + 0.5 t_3-density(x/4)) in the radial variable x=|z|^2.
# Fit R(w) = F(x) + (n+1)/2 log(1+x), w = x/(1+x), by a0 + sum_k a_k log(1+gamma_k w).
# ---------------------------------------------------------------------------
def check_kernel_mixture(n=3.0):
    print("\n[5] Student-t kernel mixtures approximate a log-regular generator uniformly on [0, inf)")
    def F(x):
        z = np.sqrt(x)
        return np.logaddexp(np.log(0.5) + logt1(z, n), np.log(0.5) + logt1(z / 2.0, n) - np.log(2.0))
    w = np.linspace(0, 1 - 1e-12, 20001)
    x = w / (1 - w)
    R = F(x) + (n + 1) / 2 * np.log1p(x)
    for gammas in ([1.0], [-0.5, 1.0, 5.0], [-0.9, -0.5, 1.0, 5.0, 30.0]):
        X = np.column_stack([np.ones_like(w)] + [np.log1p(g * w) for g in gammas])
        coef, *_ = np.linalg.lstsq(X, R, rcond=None)
        err = np.max(np.abs(X @ coef - R))
        print(f"   K={len(gammas)} kernels: sup error over all x in [0, inf): {err:.2e}")


if __name__ == "__main__":
    check_bounded_past()
    check_location_scale()
    check_sv()
    check_kernel_mixture()
    check_garch()
