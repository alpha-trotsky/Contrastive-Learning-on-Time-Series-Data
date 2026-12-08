# Non-compact extension theorem: progress on the proof

Companion to `scope.md` (the plan) and to Section 4 of `main.tex`. Numbers such as Def 4.10, Thm 4.12,
Lem 4.14, Cor 4.15, Prop 4.16 and Rem 4.19 refer to `main.pdf`. Numerical checks are in
`checks/noncompact_checks.py`. Run it with `python3 notes/score_tails/checks/noncompact_checks.py`; it takes
about 10 seconds.

**Status (December 2026).** The results below are now Section 5 of `main.tex` ("Universal Approximation
with the Right Tail"), with proofs in Appendix A, and the GARCH experiment is Section 6.9 there
(`test_bed/analysis/garch_tail.py`). Two items changed since this note was first written:

- **Gap 1 is closed.** A density version of Breiman's lemma (§8 below, now in `main.tex` as
  Lem 5.16) proves condition (M) for GARCH(1,1)-$t$ from the distributional Kesten–Goldie tail of the
  volatility. The GARCH corollary is therefore proved modulo Kesten–Goldie only.
- **Training does not find the right tail by itself.** On simulated GARCH-$t$, InfoNCE with a free
  future-only residual learns a decay rate far from the truth ($\approx5.8$ for the kernel family against
  $1.71$, $0.42\pm0.34$ for the log-tail family), because the loss sees the tail only through its mass
  (Prop 3.5). Tying the future-only part to a pre-fitted marginal with a Hill tail recovers it. See §10.

Each result is tagged with how far it has been checked:

- **[proved]**: complete proof below.
- **[proved mod. cit.]**: complete, given a cited standard result.
- **[sketch]**: the argument is given but has gaps that are named.
- **[heuristic + numerics]**: a computation that has not been made rigorous, plus a numerical check.

---

## 0. Summary: what changed relative to the scope

1. **The right metric is the Hilbert projective metric.** For a fixed past, the Hilbert distance between the
   forecast and the truth equals the oscillation in $v$ of the score error $s-\log r$ (Lemma 1). So "uniform
   error up to $c(u)$" (Part 1 of the candidate theorem) and "every event is over-forecast by a factor in
   $[e^{-\varepsilon},e^{\varepsilon}]$" (Part 2) are *the same statement*. Part 2 does not merely follow from
   Part 1. KL, energy distance and bank ESS bounds then follow at once.

2. **Part 1 is proved, and it is an iff, once Stage 1 is restated as "local in the past, global in the
   future"** (Thm 3). The proof is Stone–Weierstrass on the compactification $K\times\bar{\mathbb B}$, together
   with a closure lemma (Prop 2) that also gives the converse. With this architecture, tail regularity and an
   exactly represented $\beta$ are *necessary*, not just sufficient.

3. **Stage 1 as literally scoped (data with bounded pasts) is degenerate.** Every $v$ satisfies the mass-balance
   identity $\int r(u,v)\,\mu_u(du)=1$. It forces $\beta=0$ on a set of pasts with positive probability, and
   those pasts carry the entire tail of the marginal (Prop 4). The effect of Lem 4.14 and Cor 4.15, where the
   past lightens the tail, can only happen with **unbounded pasts**: extreme futures are explained by extreme
   pasts. Check 1: once the bivariate $t$ is restricted to $|u|\le2$, it has $\beta=0$.

4. **The coefficient of the log term must be exact.** If it is only approximated, the guarantee becomes a
   weighted one: the tail index is correct to within $\varepsilon$, but the tail constants are not
   (Prop 5). Dropping the ray-limit assumption leads to the same place, so the two relaxations have the same
   cost.

5. **A global result on both sides (Stage 2) for a class that relaxes Prop 4.16** (Thm 9). The class is a
   location–scale model $v=m(u)+\sigma(u)A\varepsilon$ with Student-$t$ noise, or any spherical noise whose
   log-density decays logarithmically, nonlinear $m$ and $\sigma$, and an arbitrary law for the past. A sum of
   two-tower Student-$t$ kernels has error $\le\varepsilon$ on all of $\mathbb R^{d_u}\times\mathbb R^{d_v}$,
   so every loss is controlled: the one-way, reverse, two-way and joint losses. This class contains the
   joint elliptical $t$ (recovering Prop 4.16), heteroskedastic nonlinear $t$-regression, and GARCH-$t$ when
   the past is the state $(v_{t-1},\sigma_{t-1})$.

6. **Open question 3 is partly answered** (Prop 10, Rem 11).
   - In location–scale data, $\beta=(n-\alpha)_+$, where $n$ is the noise tail index and $\alpha$ the tail
     index of the conditional scale.
   - For stationary GARCH(1,1) with $t_n$ innovations, Kesten's exponent always satisfies $\alpha<n$, so
     $\beta=n-\alpha>0$. For example, $(a,b,n)=(0.08,0.90,6)$ gives $\alpha=4.29$ and $\beta=1.71$; a Hill
     estimate on simulated data gives 3.8–4.3.
   - Log-normal stochastic volatility is **not** log-regular: $\log r\approx-a(\log|v|)^2$. That is a fourth
     tail class, between the log-tail scores and the coercive ones.

7. **Two corrections to the scope.**
   - The caveat "a tanh-MLP on raw $v$ … can't match an arbitrary continuous $\ell^\star$" does not follow
     from Rem 4.19. That remark is about a single network, and step-function profiles approximate continuous
     ones uniformly. I believe the claim is false for deep encoders (Rem 12). What is genuinely necessary is
     the *exact log term*, not the compactification.
   - Control in the Hilbert metric is a phenomenon of heavy tails. For Gaussian conditionals, any location
     error that is not exact gives $d_H=\infty$ (Rem 13).

---

## 1. The metric

**Definition.** For mutually absolutely continuous probability measures $p,q$,

$$d_H(p,q)=\operatorname*{ess\,sup}\log\frac{dq}{dp}-\operatorname*{ess\,inf}\log\frac{dq}{dp}\in[0,\infty].$$

This is Hilbert's projective metric restricted to probability densities.

**Lemma 1 (Hilbert metric = oscillation of the score error) [proved].** Let $p,q$ be as above with
$d_H(p,q)=\delta<\infty$.

1. $e^{-\delta}\le q(B)/p(B)\le e^{\delta}$ for every Borel $B$ with $p(B)>0$.
2. $\mathrm{KL}(p\Vert q)\le\min\{\delta,\tfrac12\delta^2e^{\delta}\}$.
3. If $p$ has a finite first moment, then $D_E(p,q)\le(e^{\delta}-1)^2\,\mathbb E_p|X-X'|$.
4. Let $s$ be a score and $u$ a past. If $\operatorname{osc}_v[s(u,\cdot)-\log r(u,\cdot)]<\infty$, then
   $Z(u)<\infty$ and
   $$d_H\big(\nu^s_{v|u},\mu_{v|u}\big)=\operatorname{osc}_v\big[s(u,\cdot)-\log r(u,\cdot)\big].$$
   In the same way, $d_H(\nu^s,\mu)=\operatorname{osc}_{u,v}(s-\log r)$, and the reverse conditional gives
   $\operatorname{osc}_u$.
5. In the limit of a large bank,
   $\mathrm{ESS}/N\ge e^{-2\delta}/\mathbb E_{\mu_v}[r(u,\cdot)^2]$, where $\delta$ is the Hilbert distance
   in item 4.

*Proof.*

1. $\int (dq/dp)\,dp=1$ forces $\operatorname{ess\,sup}\log(dq/dp)\ge0\ge\operatorname{ess\,inf}\log(dq/dp)$.
   Hence $|\log dq/dp|\le\delta$, and the bound follows by integrating over $B$.
2. Let $h=\log dp/dq$, so that $|h|\le\delta$. Then $\mathrm{KL}=\int h\,dp\le\delta$. Taylor's theorem gives
   $e^{-h}\le1-h+\tfrac12h^2e^{|h|}$. Integrating against $p$ and using $\int e^{-h}dp=1$ gives
   $0\le-\mathrm{KL}+\tfrac12\delta^2e^\delta$.
3. Write $\sigma=q-p=\eta\,p$ with $|\eta|\le e^\delta-1$. Then
   $D_E(p,q)=-\iint|x-y|\,\sigma(dx)\sigma(dy)\le(e^\delta-1)^2\iint|x-y|\,p(dx)p(dy)$.
4. $dq/dp=e^{s-\log r}/Z(u)$, and the normalizer does not change the oscillation. Finiteness of $Z(u)$
   follows from $e^{s}\le e^{\sup(s-\log r)}\,r$ and $\int r(u,\cdot)\,d\mu_v=1$.
5. Write $\rho=d\nu^s_{v|u}/d\mu_v=r\cdot d\nu^s_{v|u}/d\mu_{v|u}\le e^\delta r$, then apply Thm 4.5.
∎

Why this is the right target:

- Taking $B=\{|v|>t,\ v/|v|\in C\}$ in item 1 shows that $d_H\le\varepsilon$ means the forecast has the right
  tail index, the right angular measure and the right tail constants, each up to $e^{\pm\varepsilon}$, at every
  threshold $t$.
- Items 2–3 show that $d_H$ dominates both KL and the energy distance. Prop 3.5 shows that KL and the energy
  distance can disagree, and $d_H$ controls both at once.
- "Universality in $d_H$" is the notion of non-compact universality the scope asks for.

For a family $\mathcal S$ and a set $K$ of pasts, call $\mathcal S$ **$d_H$-universal on $K$** if
$\inf_{s\in\mathcal S}\sup_{u\in K}d_H(\nu^s_{v|u},\mu_{v|u})=0$.

---

## 2. The closure lemma

**Proposition 2 (compactification principle) [proved].** Let:

- $X$ be a set;
- $\iota:X\to\mathcal K$ a map into a compact Hausdorff space with dense image;
- $\mathcal R\subseteq C(\mathcal K)$ uniformly dense;
- $D$ a finite-dimensional space of real functions on $X$ (the "divergent features").

Then for $F:X\to\mathbb R$,

$$\inf_{d\in D,\ a\in\mathcal R}\ \sup_X|F-d-a\circ\iota|=0\iff F\in D+C(\mathcal K)\circ\iota .$$

*Proof.*

- ($\Leftarrow$) This is immediate from the density of $\mathcal R$.
- ($\Rightarrow$) Let $D_0=D\cap\ell^\infty(X)$ and choose a complement $D=D_0\oplus D_1$, so that
  $D_1\cap\ell^\infty=\{0\}$. Take $d_n+a_n\circ\iota\to F$ uniformly. Then $d_n-d_m$ is bounded, since the
  $a_n$ are, so $d_n-d_m\in D_0$, and the $D_1$-components of all $d_n$ coincide; call that component $d^1$.
- Hence $F-d^1$ is a uniform limit of elements of $W=D_0+C(\mathcal K)\circ\iota\subseteq\ell^\infty(X)$.
- The map $a\mapsto a\circ\iota$ is an isometry, since $\iota(X)$ is dense, so $C(\mathcal K)\circ\iota$ is
  complete and therefore closed. A closed subspace plus a finite-dimensional one is closed, so $W$ is closed
  and $F\in d^1+W\subseteq D+C(\mathcal K)\circ\iota$. ∎

The lemma says exactly what an architecture must contain to be uniformly universal on a non-compact space:

- every divergent part of the target must be represented **exactly** (the space $D$);
- what remains must extend continuously to a compactification on which the residual encoders are dense.

Each assumption on the data then has a matching architectural component, and a missing component is a genuine
obstruction rather than a gap in the proof.

---

## 3. The positive result, local in the past

Notation:

- $\phi(v)=v/(1+|v|)$ maps $\mathbb R^{d_v}$ homeomorphically onto the open unit ball $\mathbb B$;
- $S$ is the unit sphere in $\mathbb R^{d_v}$.

**Assumption $\mathrm{TR}_K$ (tail-regular on a compact set $K$ of pasts).** $\log r$ has a version that is
continuous on $K\times\mathbb R^{d_v}$, and there are $\beta\in C(K)$ and $\ell^\star\in C(K\times S)$ with

$$\sup_{u\in K,\ \theta\in S}\big|\log r(u,t\theta)+\beta(u)\log t-\ell^\star(u,\theta)\big|\xrightarrow[t\to\infty]{}0.$$

Since $\ell^\star$ is continuous, this is the scope's "$t\to\infty,\ \theta'\to\theta$, uniformly" condition.

**Lemma 3.0 [proved].** $\mathrm{TR}_K$ holds if and only if $R(u,v)\coloneqq\log r(u,v)+\beta(u)\log(1+|v|)$,
pulled back along $(u,v)\mapsto(u,\phi(v))$, extends to a continuous function on the compact set
$K\times\bar{\mathbb B}$, with boundary values $\ell^\star$.

*Proof.*

- ($\Rightarrow$) Take $(u_n,w_n)\to(u_0,\theta)$ with $|\theta|=1$.
  - If $|w_n|=1$, the values are $\ell^\star(u_n,w_n)\to\ell^\star(u_0,\theta)$.
  - If $|w_n|<1$, put $t_n=|w_n|/(1-|w_n|)\to\infty$ and $\theta_n=w_n/|w_n|$. Then
    $|R(u_n,t_n\theta_n)-\ell^\star(u_0,\theta)|$ is bounded by the uniform ray error, plus
    $|\ell^\star(u_n,\theta_n)-\ell^\star(u_0,\theta)|$, plus $\max_K|\beta|\log(1+1/t_n)$. All three tend
    to 0.
- ($\Leftarrow$) A continuous function on a compact set is uniformly continuous. ∎

**Architecture.** Let $\mathcal B\subseteq C(K)$ be a finite-dimensional space of past heads, such as the
constants. Define

$$\mathcal S_{\mathcal B}=\Big\{-b(u)\log(1+|v|)+\big\langle\tilde f(u),\tilde g(\phi(v))\big\rangle:\ b\in\mathcal B,\ \tilde f,\tilde g\ \text{MLPs, any width and } d_z\Big\},$$

with any continuous non-polynomial activation. This is a plain two-tower inner product: the past embedding is
$(b(u),\tilde f(u))$ and the future embedding is $(-\log(1+|v|),\tilde g(\phi(v)))$.

**Theorem 3 (local in the past, global in the future) [proved].** Assume that $\log r$ is continuous on
$K\times\mathbb R^{d_v}$. Then the following are equivalent:

1. $\mathcal S_{\mathcal B}$ is $d_H$-universal on $K$: for every $\varepsilon>0$ there is
   $s\in\mathcal S_{\mathcal B}$ with $\sup_{u\in K}\operatorname{osc}_v[s(u,\cdot)-\log r(u,\cdot)]\le\varepsilon$.
2. $\mathrm{TR}_K$ holds with $\beta\in\mathcal B$.

Under (ii), every past $u\in K$, every Borel $B$ and every such $s$ satisfy
$e^{-\varepsilon}\le\nu^s_{v|u}(B)/\mu_{v|u}(B)\le e^{\varepsilon}$. In addition
$J^{\mathrm{KL}}_{v|u}$ restricted to $K$ is at most $\min(\varepsilon,\tfrac12\varepsilon^2e^\varepsilon)$, and
the energy-distance and ESS bounds of Lemma 1 hold.

*Proof.*

- **(ii)⇒(i).** By Lemma 3.0, $R\in C(K\times\bar{\mathbb B})$.
  - Finite sums $\sum_ja_j(u)b_j(w)$ form a point-separating unital subalgebra of $C(K\times\bar{\mathbb B})$,
    so by Stone–Weierstrass one of them is within $\varepsilon/4$ of $R$.
  - Replace each $a_j$ (on the compact set $K$) and each $b_j$ (on the compact set $\bar{\mathbb B}$) by an
    MLP, accurate enough that the total error is $\le\varepsilon/4$. This uses
    $|ab-\hat a\hat b|\le|a-\hat a||b|+|\hat a||b-\hat b|$.
  - Set $\tilde f=(\hat a_j)_j$, $\tilde g=(\hat b_j)_j$ and $b=\beta$. Then $|s-\log r|\le\varepsilon/2$, so
    the oscillation is $\le\varepsilon$.
- **(i)⇒(ii).**
  - First, $\sup_u\operatorname{osc}_v\le\varepsilon$ gives functions $c_\varepsilon(u)$ with
    $|s-\log r-c_\varepsilon|\le\varepsilon/2$. The function $c'(u)\coloneqq s(u,0)-\log r(u,0)$ is continuous
    and within $\varepsilon/2$ of $c_\varepsilon$, so $|s-\log r-c'|\le\varepsilon$.
  - Hence $\log r$ is a uniform limit of $\mathcal S_{\mathcal B}+C(K)$ on $X=K\times\mathbb R^{d_v}$.
  - Apply Prop 2 with $\iota(u,v)=(u,\phi(v))$, $D=\{-b(u)\log(1+|v|):b\in\mathcal B\}$, and $\mathcal R$ the
    two-tower residuals plus the functions of $u$, which form a dense set. It gives
    $\log r+b\log(1+|v|)\in C(K\times\bar{\mathbb B})\circ\iota$ for some $b\in\mathcal B$.
  - Lemma 3.0 then gives $\mathrm{TR}_K$ with $\beta=b$.
- The consequences follow from Lemma 1. ∎

**Example (joint elliptical $t$).**

- Lem 4.14 gives $\mathrm{TR}_K$ on **every** compact $K\subseteq\mathbb R^{d_u}$, with the constant
  $\beta=d_u$. In the proof of Lem 4.14, the $o(1)$ terms are uniform over compact sets of $u$, because $Ku$,
  $q_u$ and $C_1(u)$ are continuous.
- So $\mathcal S_{\{\text{const}\}}$, a single learned scalar times $-\log(1+|v|)$ plus a compactified residual,
  is $d_H$-universal on every compact set of pasts.

**Corollary 3.1 (the full one-way loss on non-compact pasts) [proved].** Let $\mathrm{TR}_{K_R}$ hold on every
ball $K_R=\{|u|\le R\}$ with the same constant $\beta$. Let
$M(u)\coloneqq\operatorname{osc}_v[\log r(u,v)+\beta\log(1+|v|)]$ satisfy

$$\mathbb E_{\mu_u}M<\infty,\qquad\sup_{|u|=R}M(u)\cdot\mu_u(|u|>R)\xrightarrow[R\to\infty]{}0 .$$

Then for every $\varepsilon$ there is a score with $J^{\mathrm{KL}}_{v|u}(s)\le\varepsilon$ that also satisfies
the Hilbert control of Theorem 3 on $K_R$. It is the score of Theorem 3 with $\tilde f$ composed with the
radial retraction $\pi_R(u)=u\min(1,R/|u|)$.

*Proof.* For $|u|>R$ we have $s(u,\cdot)=s(\pi_Ru,\cdot)$, and $\beta$ is constant, so

$$\operatorname{osc}_v(s-\log r)(u,\cdot)\le\operatorname{osc}_v(s-\log r)(\pi_Ru,\cdot)+M(\pi_Ru)+M(u).$$

Since $\mathrm{KL}\le d_H$, it follows that
$J\le\varepsilon/2+\sup_{|u|=R}M\cdot\mu_u(|u|>R)+\mathbb E[M\,\mathbf 1_{|u|>R}]$. Choose $R$ and then $s$. ∎

For the joint $t$ distribution, $M(u)=O(\log(1+|u|))$ (check 1b gives $M(u)/\log(1+u)\to\approx5=\nu+d$ for
$\nu=3$, $d=2$). The conditions hold because $\mu_u(|u|>R)\sim R^{-\nu}$. **This is the scope's Part 2 for the
real, non-compact data.**

---

## 4. Why bounded pasts are the wrong Stage 1

**Proposition 4 (mass balance) [proved].** Under Ass 2.1 (A1–A2) with $p_v>0$:

1. $\int r(u,v)\,\mu_u(du)=1$ for almost every $v$.
2. Suppose $\mu_u$ is concentrated on a set $K$ on which the ray convergence of $\mathrm{TR}_K$ holds uniformly,
   with $\beta$ measurable and $\ell^\star$ continuous and bounded. Then $\beta\ge0$ $\mu_u$-almost everywhere,
   and for every $\theta\in S$
   $$\int_{\{\beta=0\}}e^{\ell^\star(u,\theta)}\,\mu_u(du)=1,\qquad\text{in particular}\quad\mu_u(\beta=0)\ge e^{-\sup\ell^\star}>0 .$$

*Proof.*

1. For Borel $B$, Fubini gives $\int_B\!\int r\,d\mu_u\,d\mu_v=\mu(U\times B)=\mu_v(B)$.
2. By polar coordinates, for almost every $\theta$ there are $t_k\to\infty$ at which (i) holds at $t_k\theta$:
   $$1=\int t_k^{-\beta(u)}e^{\ell^\star(u,\theta)+o(1)}\,\mu_u(du),$$
   where the $o(1)$ is uniform in $u$.
   - If $\mu_u(\beta<0)>0$, monotone convergence sends the right-hand side to $\infty$.
   - So $\beta\ge0$, and dominated convergence (using $t^{-\beta}\le1$) gives the identity for almost every
     $\theta$.
   - Continuity of $\ell^\star$ extends it to every $\theta$. ∎

**Consequences.** When the data's pasts are bounded and tail-regular:

- A set of pasts with positive probability has $\beta=0$, and these pasts carry the whole tail of the
  marginal. On them the truth is saturating, so a saturating score with a compactified future encoder is
  already $d_H$-universal (Theorem 3 with $\mathcal B=\{0\}$). The separation in Part 3 of the scope fails
  there.
- A *constant* $\beta$ must be 0. A positive $\beta$ is possible only on the remaining pasts, and then $\beta$
  is a non-constant continuous function that vanishes on a set of positive mass. No smooth head represents such
  a function exactly, so by Theorem 3 $d_H$-universality fails and only Prop 5 below applies.

The joint $t$ distribution escapes this because the ray convergence is **not uniform** over
$u\in\mathbb R^{d_u}$. The integral in (i) is carried by pasts with $|u|\asymp t$: extreme futures are explained
by extreme pasts.

Check 1 restricts the bivariate $t$ ($\nu=3$, $\rho=0.6$) to $|u|\le2$:

| $v$ | full data: $\log r(0.5,v)+\log v$ | past restricted: $\log r_R(0.5,v)$ |
|---|---|---|
| $10^1$ | 0.138 | −0.276 |
| $10^3$ | −0.018 | −0.374 |
| $10^5$ | −0.019 | −0.375 |

The full data has $\beta=1=d_u$. Once the past is restricted, $\log r$ levels off, so $\beta=0$.

**Recommendation.** Restate Stage 1 as "data with unbounded pasts; approximation uniform over a compact set of
pasts and over all futures". That is Theorem 3 together with Corollary 3.1.

---

## 5. Relaxing the ray conditions: index-level universality

Let $\psi(v)=1+\log(1+|v|)$.

**Assumption $\mathrm{W}_K$.** $\log r$ is continuous on $K\times\mathbb R^{d_v}$, and there are $\beta\in C(K)$
and a function $c$ on $K$ with

$$\sup_{u\in K}\big|\log r(u,v)+\beta(u)\log(1+|v|)-c(u)\big|=o\big(\log|v|\big)\qquad(|v|\to\infty).$$

This assumption has no ray limits, allows slowly varying corrections, and allows $\beta$ to be any
continuous function of $u$.

**Proposition 5 (approximate log rate: correct index, not correct constants) [proved].** Let
$b,\tilde f,\tilde g$ all be MLPs. Under $\mathrm W_K$, for every $\varepsilon$ there is a score
$s=-b(u)\log(1+|v|)+\langle\tilde f(u),\tilde g(\phi(v))\rangle$ and a continuous $c'$ with

$$|s-\log r-c'(u)|\le\varepsilon\,\psi(v)\quad\text{on }K\times\mathbb R^{d_v}.$$

Fix $u\in K$, and suppose $\mu_{v|u}$ is regularly varying with index $\kappa>\varepsilon$. Then:

- $Z(u)<\infty$;
- $|\log\varrho_t(u)|\le\varepsilon\log t+C(u,\varepsilon)$ for $t\ge1$, so the forecast's tail index lies
  within $\varepsilon$ of the truth's;
- $J^{\mathrm{KL}}$ is $O(\varepsilon)$ on $K$.

Conversely (sketch), if this weighted approximation is possible for every $\varepsilon$, then
$\mathrm W_K$ holds: the heads $b_\varepsilon$ are Cauchy in $C(K)$, because
$|b_\varepsilon-b_{\varepsilon'}|\log|v|=O((\varepsilon+\varepsilon')\psi)$.

*Proof.*

- **Making $c$ continuous.** Evaluating $\mathrm W_K$ at one fixed $v_0$ shows that $c-\log r(\cdot,v_0)$ is
  bounded, so we may take $c$ continuous. Then $R=\log r+\beta\log(1+|v|)-c$ is continuous and $o(\psi)$
  uniformly on $K$.
- **Truncating the residual.** Pick $T$ with $|R|\le\varepsilon\psi$ for $|v|\ge T$. Pick a continuous cutoff
  $\chi$ with $\chi=1$ on $[0,T]$ and $\chi=0$ on $[T+1,\infty)$. Then $\tilde R=\chi(|v|)R$ extends by 0 to
  $K\times\bar{\mathbb B}$, and $|R-\tilde R|\le\varepsilon\psi$.
- **Approximating.** Approximate $\tilde R$ as in Theorem 3, within $\varepsilon$. Approximate $\beta$ by an
  MLP $b$, within $\varepsilon$ on $K$. Adding up, the total error is $\le3\varepsilon\psi$; rescale
  $\varepsilon$.
- **Tail bound.** Let $h=s-\log r-c'$, so $d\nu/d\mu_{v|u}=e^h/\mathbb E e^h$ and
  $e^{-\varepsilon}(1+|v|)^{-\varepsilon}\le e^h\le e^{\varepsilon}(1+|v|)^{\varepsilon}$. Karamata's theorem
  gives
  $\mathbb E[(1+|v|)^{\pm\varepsilon}\mathbf 1_{|v|>t}]\sim\frac{\kappa}{\kappa\mp\varepsilon}t^{\pm\varepsilon}\mu_{v|u}(|v|>t)$,
  which yields the bound on $\varrho_t$.
- **KL bound.** $\mathrm{KL}=\mathbb E[-h]+\log\mathbb E e^h\le\varepsilon\,\mathbb E\psi+\log\mathbb E e^{\varepsilon\psi}$.
∎

Two remarks on this proof:

- **Truncation is legitimate here.** The residual is truncated exactly as Stuart–Wolf truncate. In the weighted
  norm this costs nothing; what can *never* be truncated is the log term. This places Stuart–Wolf's
  construction within the hierarchy below.
- **Literature.** This is universality in the weighted space with weight $\psi$, in the sense of Cuchiero,
  Schmocker and Teichmann (global universal approximation in weighted spaces), and the result should be
  positioned there. The $d_H$ result of Theorem 3 is the stronger, unweighted sup-norm statement on a
  compactification.

### The hierarchy: what each assumption buys

| assumption on $\log r$ over $K\times\mathbb R^{d_v}$ | architecture | guarantee |
|---|---|---|
| none beyond continuity | truncated score (Stuart–Wolf) | KL only (on compact sets of pasts) |
| $\mathrm W_K$: $-\beta(u)\log\lvert v\rvert+o(\log\lvert v\rvert)$ | MLP head $b(u)$ + residual | tail **index** within $\varepsilon$ (Prop 5) |
| $\mathrm{TR}_K$ with $\beta$ **exactly** in $\mathcal B$ | exact head + compactified residual | $d_H\le\varepsilon$: tail **constants** on every event (Thm 3) |
| location–scale structure, unbounded pasts | Student-$t$ kernels | $d_H\le\varepsilon$ **globally**, for all four losses (Thm 9) |

Each step is an iff for the stated architecture (Prop 2). So relaxing a ray condition is not a technical
loss: you move one row up and lose the corresponding guarantee.

**Remark 13 (Hilbert control is a heavy-tail phenomenon) [proved].**

- **The divergent coefficient must be exact.** Prop 2 requires the coefficients of the divergent features to
  be exact. In Theorem 3 the divergent feature is $\log(1+|v|)$, so $\beta$ must be exact.
- **Gaussian conditionals fail.** Take $v|u\sim N(m(u),\sigma^2)$. Then
  $\log r=-|v-m(u)|^2/2\sigma^2+\dots$, and *any* location error gives
  $s-\log r\ni\langle v,m-\hat m\rangle/\sigma^2$, which is unbounded. So $d_H=\infty$, and indeed a slightly
  mis-centred Gaussian has relative error $e^{t\delta}$ in its far tail.
- **Student-$t$ kernels succeed.** With a Student-$t$ kernel, location and scale enter *inside* the logarithm,
  $\log(\sigma^2+|v-m|^2)$. Their errors then change $s$ by a bounded amount that tends to 0 at infinity.
- **Conclusion.** Polynomial tails are exactly the regime in which tail accuracy relative to the truth can be
  achieved approximately. This is a second, independent reason to prefer log-tail scores on heavy-tailed data.

---

## 6. Separation (Part 3) for the whole class

**Proposition 6 [proved, given Thm 4.12].** Fix a past $u$ and make two assumptions:

- $\mu_v$ satisfies Ass 4.9 with index $\nu$ and angular measure $\Lambda$;
- $\log r(u,\cdot)$ has log-decay rate $\beta(u)$ and a bounded profile $\ell^\star(u,\cdot)$ (Def 4.10, read
  as a score with $Z=1$), as under $\mathrm{TR}_K$.

Let $s$ have log-decay rate $\beta_s$ and amplification $\bar A_s(u)\in(0,\infty)$. Then

$$\varrho_t(u)\sim\frac{(\nu+\beta(u))\,\bar A_s(u)}{(\nu+\beta_s)\int e^{\ell^\star}d\Lambda}\;t^{\beta(u)-\beta_s}.$$

Three consequences:

- **Saturating scores** ($\beta_s=0$) over-forecast at the rate $t^{\beta(u)}$.
- **Coercive scores** give $\varrho_t\to0$, by Cor 4.13(iii) applied with exponent $\beta(u)$.
- **Unbounded scores**: $\sup_vs=\infty$ together with $\sup_v\log r<\infty$ gives $d_H=\infty$. If they grow
  linearly, $Z=\infty$ (Props 4.2–4.3).

For $d_H<\infty$ one needs $\beta_s=\beta(u)$ *and* $s-\log r(u,\cdot)$ bounded.

*Proof.* The true conditional is the tilted model of the score $\log r(u,\cdot)$, and that score satisfies
(R1–R2). Apply Thm 4.12 to it and to $s$, then divide. ∎

This generalizes Cor 4.15 from the elliptical $t$ to every tail-regular past. By Prop 4 the separation is
non-trivial only where $\beta(u)>0$, which requires unbounded pasts in the data.

---

## 7. Global on both sides: a location–scale family (Stage 2)

### 7.1 Assumptions

**Assumption LS.**

- $U=\mathbb R^{d_u}$, with any past law $\mu_u$.
- $v=m(u)+\sigma(u)A\varepsilon$, where $\varepsilon$ is independent of $u$, $A$ is an invertible matrix, and
  $m$ and $\sigma>0$ are continuous.
- $\varepsilon$ has a spherical density $e^{F(|z|^2)}$, with $F$ continuous on $[0,\infty)$ and
  - **(N)** $F(x)+\tfrac{n+d_v}{2}\log(1+x)\to F_\infty\in\mathbb R$ as $x\to\infty$, for some $n>0$. For
    Student-$t_n$ noise, $F(x)=c-\frac{n+d_v}2\log(1+x/n)$.
- **(M)** The marginal density $p_v$ is continuous, positive and tail-regular: for some $\gamma$,
  $\log p_v+\gamma\log(1+|v|)$ extends continuously to $\bar{\mathbb B}$ via $\phi$. This is a condition on the
  future alone.
- **(E)** For every $\eta>0$ the past-encoder class contains $(\hat m,\hat\sigma)$ with
  $|\hat m-m|\le\eta\sigma$ and $|\hat\sigma-\sigma|\le\eta\sigma$ on all of $\mathbb R^{d_u}$. This is accuracy
  relative to the conditional scale.

### 7.2 Two lemmas

**Lemma 7 (Student-$t$ kernels are dense among log-regular profiles) [proved].** The span of
$\{1\}\cup\{\log(1+\gamma w):|\gamma|<1\}$ is uniformly dense in $C[0,1]$.

*Proof.* Let a signed measure $\rho$ on $[0,1]$ annihilate this span. Then

$$0=\int\log(1+\gamma w)\,\rho(dw)=\sum_{j\ge1}\frac{(-1)^{j+1}\gamma^j}{j}\int w^j\,d\rho\quad\text{for }|\gamma|<1,$$

where termwise integration is valid because the series converges uniformly. So every moment of $\rho$
vanishes, $\rho=0$ by Weierstrass, and the span is dense by Hahn–Banach. ∎

Check 5 tests this on a two-scale $t_3$ mixture. With $K=1,3,5$ kernels, the sup error over all
$x\in[0,\infty)$ is $1.4$, $0.39$ and $0.025$ respectively.

**Lemma 8 (relative accuracy from compactified encoders) [proved].** Suppose there is a continuous
$w\ge1$ with $\sigma\ge c_\sigma w$ and $(m,\sigma)/w$ extending continuously to $\bar{\mathbb B}$ via $\phi$.
Then $\hat m=w\cdot\tilde m(\phi(u))$ and $\hat\sigma=w\cdot\tilde\sigma(\phi(u))$, with MLPs
$\tilde m,\tilde\sigma$ on $\bar{\mathbb B}$, satisfy (E).

*Proof.* Approximate $(m,\sigma)/w\circ\phi^{-1}\in C(\bar{\mathbb B})$ within $\eta c_\sigma$ and multiply
by $w\le\sigma/c_\sigma$. ∎

Examples:

- For the joint $t$ and for GARCH, $w=1+|u|$ works. I expect, but have not checked, that plain ReLU encoders,
  which are positively homogeneous at infinity, also satisfy (E) with this $w$.
- If $\sigma$ is bounded and $m$ is linear (homoskedastic AR), $m$ must be represented exactly by a linear
  layer. This is again Prop 2.

### 7.3 The theorem

**Architecture.** Let $G(v)=(A^{-1}v,0)$ and $F_k(u)=(A^{-1}\hat m(u),\,\hat\sigma(u)/\sqrt{c_k})$. Define

$$s(u,v)=\sum_{k=0}^{K}a_k\log\big|F_k(u)-G(v)\big|^2+b\log\hat\sigma(u)+\gamma\log(1+|v|)+\hat\rho(\phi(v)).$$

Each term in the sum is a two-tower $L^2$ distance inside a logarithm, that is, a Student-$t$ kernel score
(eq. (11), Ex 4.11(d)). The scales $c_k$ are fixed and the future encoder $G$ is linear. Learning $A$ amounts to learning a
linear future encoder.

**Theorem 9 [proved, given (M) and (E)].** Under LS, (N), (M) and (E):

1. **Exactness for $t$ noise.** If $\varepsilon\sim t_n$, then with $F=(A^{-1}m,\sqrt n\,\sigma)$,
   $$\log r=\text{const}+n\log\sigma(u)-\frac{n+d_v}{2}\log|F(u)-G(v)|^2-\log p_v(v).$$
2. **Global universality.** For every $\varepsilon>0$ some member of the family satisfies
   $$\sup_{u\in\mathbb R^{d_u},\,v\in\mathbb R^{d_v}}|s-\log r-\text{const}|\le\varepsilon.$$
   By Lemma 1 this gives $d_H\le2\varepsilon$ for the forecast at **every** past, for the joint model and for
   the reverse conditional. So the one-way, reverse, two-way and joint losses are all controlled, including
   the tail constants on both sides.

*Proof.*

- **Step 0.** $\log r=\log p(v|u)-\log p_v(v)$ and
  $\log p(v|u)=-d_v\log\sigma-\log|\det A|+F(x)$, where $x=|A^{-1}(v-m)|^2/\sigma^2$. For $t$ noise,
  $1+x/n=|F-G|^2/(n\sigma^2)$, which gives part 1.
- **Step 1.** Write $w=x/(1+x)$, so $1+x=1/(1-w)$. By (N), $R(w)=F(x)+\frac{n+d_v}2\log(1+x)$ lies in
  $C[0,1]$. By Lemma 7, $R(w)$ is within $\varepsilon/4$ of $a_0'+\sum_{k\ge1}a_k\log(1+\gamma_kw)$.
  Since $\log(1+\gamma w)=\log(1+c x)-\log(1+x)$ with $c=1+\gamma>0$,
  $$F(x)=a_0'+\sum_{k\ge0}a_k\log(1+c_kx)\pm\tfrac\varepsilon4,$$
  uniformly in $x\in[0,\infty)$, hence uniformly in $(u,v)$. Here $c_0=1$ and
  $a_0=-\frac{n+d_v}2-\sum_{k\ge1}a_k$.
- **Step 2.** $\log(1+c_kx)=\log|F_k-G|^2+\log c_k-2\log\sigma$, using the exact $(m,\sigma)$.
- **Step 3.** Since $|F_k-G|\ge\sigma/\sqrt{c_k}$ and
  $|\hat F_k-F_k|\le\eta\sigma(\|A^{-1}\|+c_k^{-1/2})$, we have
  $\big|\log|\hat F_k-G|^2-\log|F_k-G|^2\big|\le2|\log(1-\eta_k)|$, where
  $\eta_k=\eta(\|A^{-1}\|\sqrt{c_k}+1)$. Also $|\log\hat\sigma-\log\sigma|\le|\log(1-\eta)|$. Choose $\eta$ so
  that these errors total at most $\varepsilon/4$.
- **Step 4.** By (M), $-\log p_v=\gamma\log(1+|v|)+\rho\circ\phi$ with $\rho\in C(\bar{\mathbb B})$. Approximate
  $\rho$ by an MLP within $\varepsilon/4$. ∎

### 7.4 What the theorem covers

**Examples.**

1. **Joint elliptical $t$.**
   - Parameters: $m=Ku$, $\sigma^2=(\nu+q_u)/(\nu+d_u)$, $A=\Sigma_{v|u}^{1/2}$, $n=\nu+d_u$.
   - (M) holds with $\gamma=\nu+d_v$, and (E) holds with $w=1+|u|$.
   - Part 1 recovers the exact identity of Prop 4.16 in a different two-tower form: the past scale is moved into
     the encoder norm.
2. **Heteroskedastic nonlinear $t$-regression.** Any continuous $m,\sigma$ satisfying Lemma 8 works.
3. **GARCH(1,1)-$t$ with the state as past.**
   - Take $u=(v_{t-1},\sigma_{t-1})$, $m=0$ and $\sigma(u)=\sqrt{\omega+av_{t-1}^2+b\sigma_{t-1}^2}$.
   - (E) holds with $w=1+|u|$, since $\sigma/w\to\sqrt{a\theta_1^2+b\theta_2^2}>0$.
   - (M) holds if the stationary density has pure power asymptotics. That is a density-level form of
     Kesten–Goldie plus Breiman, which I have not proved.

### 7.5 Limits of the theorem

- **Noise shape** [proved observation, open question]. In the standardized variable $z=(v-m)/\sigma$, the tail
  profile available to Student-$t$ kernels is constant. With general linear future encoders $B_k$ it is
  $\sum_ka_k\log|B_k\theta|^2$, which is *even* in $\theta$. So noise whose tail constants are skewed is not
  reached globally in $u$ by this family. Locally in $u$ (Theorem 3) any continuous profile is fine. Whether any
  two-tower family reaches skewed tails globally is open. The difficulty sits at the corner where $u$ and $v$
  are both extreme, and there the residual is a function of $z$ that is not of two-tower form.
- **Gaussian noise.** See Remark 13: only weighted control is possible, unless $m$ and $\sigma$ are exact.

---

## 8. Which data are tail-regular (open question 3)

**Proposition 10 (the log rate of location–scale data) [proved mod. cit., at the level of distribution
tails].** Take LS with $m\equiv0$, and assume:

- $\varepsilon$ is regularly varying with index $n$;
- $\sigma(u)$, under $\mu_u$, is regularly varying with index $\alpha\neq n$.

Then:

- $\mu_{v|u}$ is regularly varying with index $n$ for every $u$;
- $\mu_v$ is regularly varying with index $\min(n,\alpha)$, by Breiman's lemma (the multivariate version is due
  to Basrak, Davis and Mikosch, 2002);
- by Prop 6, a saturating score over-forecasts tail events at the rate $t^{(n-\alpha)_+}$.

So the effective log rate is $\beta=(n-\alpha)_+$.

- If the densities have pure power asymptotics, then $\beta=(n-\alpha)_+$ in the sense of $\mathrm{TR}$.
- Check 2 uses a Pareto($\alpha$) scale with $t_n$ noise:

  | $(n,\alpha)$ | slope of $\log p_v$ | slope of $\log r$ |
  |---|---|---|
  | $(6,3)$ | $-4.000$ | $-3.000$, so $\beta=3$ |
  | $(3,6)$ | $-4.000$ | $0.000$, so $\beta=0$ |

Interpretation: **$\beta>0$ exactly when the conditional scale is heavier-tailed than the noise.** In that case
the past carries information about the size of extreme futures. Three special cases:

- A homoskedastic AR model with $t$ noise has $\sigma$ bounded, hence $\alpha=\infty$ and $\beta=0$.
  Saturating scores have the right index there; they only need the right profile.
- The joint $t$ has $n=\nu+d_u$ and $\alpha=\nu$, so $\beta=d_u$, matching Lem 4.14.
- For GARCH(1,1)-$t$, see the corollary below.

**Corollary (GARCH(1,1)-$t$) [proved mod. cit.].**

- **Setting.** Let $\sigma_t^2=\omega+(a\varepsilon_{t-1}^2+b)\sigma_{t-1}^2$ be stationary, so
  $\mathbb E\log(a\varepsilon^2+b)<0$, with $a>0$ and standardized $t_n$ innovations.
- **The root exists below $n/2$.** Let $g(s)=\mathbb E(a\varepsilon^2+b)^s$. It is convex with $g(0)=1$ and
  $g'(0)<0$. Also $g(s)\uparrow\infty$ as $s\uparrow n/2$, because $\mathbb E|\varepsilon|^n=\infty$. So the
  Kesten root $\kappa$ of $g(\kappa)=1$ lies in $(0,n/2)$.
- **Tail indices.** By Kesten–Goldie, $\sigma_t$ has tail index $\alpha=2\kappa<n$ (see also Mikosch and
  Stărică, 2000). By Breiman, $v_t$ also has index $\alpha$.
- **Conclusion.** **$\beta=n-\alpha>0$ for every stationary GARCH(1,1)-$t$.** The forecast should have index
  $n$ (the innovation's), while climatology has index $\alpha$.
- **Numbers (check 3).** $(a,b,n)=(0.08,0.90,6)$ gives $\kappa=2.144$, $\alpha=4.29$ and $\beta=1.71$. Hill
  estimates on $3\times10^6$ simulated steps are 4.32, 4.15 and 3.83 for $k=2000$, 5000 and 20000.
- **Gaussian innovations.** Here $n=\infty$ and the conditional is Gaussian:
  $\log r=-v^2/2\sigma(u)^2+(\alpha+1)\log|v|+\dots$. That is a quadratic, coercive two-tower interaction plus
  a future-only term growing like a logarithm. Coercive scores have the right *type*, but by Remark 13 only
  weighted control is possible.

**Lemma (density version of Breiman's lemma) [proved].** Let $v=\sigma A\varepsilon$ with $A$ invertible,
$\sigma\ge\sigma_0>0$ independent of $\varepsilon$, and $\varepsilon$ with a continuous, bounded, positive
density.

1. If $P(\sigma>s)\sim cs^{-\alpha}$ and $|z|^{n+d_v}p_\varepsilon(z)$ is bounded with $n>\alpha$, then
   uniformly as $t\to\infty$, $\theta'\to\theta$:
   $$t^{\alpha+d_v}p_v(t\theta')\to\lambda(\theta)=\frac{c\alpha}{|\det A|}\int_0^\infty y^{\alpha+d_v-1}p_\varepsilon(yA^{-1}\theta)\,dy\in(0,\infty).$$
2. If $E\sigma^n<\infty$ and $|z|^{n+d_v}p_\varepsilon(z)\to h(z/|z|)$ uniformly, then
   $t^{n+d_v}p_v(t\theta')\to E[\sigma^n]\,h(\hat\theta)\,|A^{-1}\theta|^{-(n+d_v)}/|\det A|$.

*Proof of 1.* Write $t^{\alpha+d_v}p_v(t\theta')=|\det A|^{-1}t^\alpha E[h_{\theta'}(\sigma/t)]$ with
$h_{\theta'}(x)=x^{-d_v}p_\varepsilon(A^{-1}\theta'/x)$ and split on $\sigma/t$:

- $\sigma/t>M$: at most $M^{-d_v}\|p_\varepsilon\|_\infty t^\alpha P(\sigma>Mt)\to cM^{-d_v-\alpha}\|p_\varepsilon\|_\infty$.
- $\sigma/t\le1/M$: $h_{\theta'}(x)\le Cx^n$, and Karamata gives
  $E[\sigma^n1_{\sigma\le s}]\sim\frac{\alpha}{n-\alpha}s^nP(\sigma>s)$, so the part tends to a constant times
  $M^{\alpha-n}$.
- $1/M<\sigma/t\le M$: the measures $t^\alpha P(\sigma/t\in\cdot)$ converge weakly to $c\alpha x^{-\alpha-1}dx$
  on $[1/M,M]$, and $h_{\theta'}\to h_\theta$ uniformly there.

Let $M\to\infty$ and substitute $y=1/x$. Part 2 is dominated convergence with the bound $C\sigma^n$. ∎

With $\sigma_t\ge\sqrt\omega$ and the Kesten–Goldie tail $P(\sigma_t>s)\sim cs^{-\alpha}$, part 1 gives (M)
for GARCH(1,1)-$t$ with $\gamma=\alpha+1$, and the decay rate $\beta=n-\alpha$ holds in the sense of
$\mathrm{TR}$, not only for distribution tails.

**Remark 11 (log-normal stochastic volatility is a fourth class) [heuristic + numerics].**

- **Setting.** $h_t=\varphi h_{t-1}+s_\eta\eta_t$ and $v_t=e^{h_t}\varepsilon_t$ with Gaussian $\varepsilon_t$.
  The past is the oracle $u=h_{t-1}$, and $s^2=s_\eta^2/(1-\varphi^2)$.
- **Laplace's method on the scale mixture.** With $L=\log|v|$,
  $$\log r(u,v)=-aL^2+aL\log L+\tfrac{\varphi u}{s_\eta^2}L+O(\log L\text{-type terms}),\qquad a=\tfrac{\varphi^2}{2s_\eta^2}.$$
- **Check 4** ($\varphi=0.95$, $s_\eta=0.25$, so $a=7.22$):
  - fitted coefficients of $L^2$ and $L\log L$: $-7.220$ and $7.235$, against the predicted $\mp7.220$;
  - shifting $u$ by 1 changes the slope in $L$ by $15.208$, against the predicted $\varphi/s_\eta^2=15.2$;
  - the six features $\{L^2,L\log L,L,\log^2L,\log L,1\}$ fit $\log r$ to within 0.009 on held-out
    $L\in[100,200]$, where $|\log r|\approx3\times10^5$.
- **Consequences.**
  - $\log r+\beta\log|v|\to-\infty$ for every $\beta$, so log-normal SV is not log-regular.
  - A log-tail score's forecast has a power tail, while the truth is lighter than every power, so
    $\varrho_t\to\infty$ faster than any power.
  - Coercive scores decay like $-|v|^2$, far faster than $-L^2$, so $\varrho_t\to0$.
  - The right score needs the divergent features $L^2$, $L\log L$ and the two-tower cross term $u\cdot L$.
    Prop 2 says this is enough, provided the residual has ray limits; the held-out fit suggests it does.
- **Caveat.** With the *observed* past instead of the oracle, the filtering distribution of $h_t$ is not
  Gaussian. I have not checked whether the $L^2$ structure survives, though I expect it does with a smaller
  $a$.

---

## 9. Corrections, gaps and a proposed final statement

**Remark 12 (the tanh caveat in the scope) [sketch].**

- **What Rem 4.19 shows.** It shows that *one* network $\langle f(u),\tanh g(v)\rangle$, with a ReLU-type $g$,
  has a piecewise-constant ray profile with finitely many values. It does not show that the *uniform closure*
  of such networks misses continuous profiles. Step functions approximate continuous functions on the sphere
  uniformly, and at radius $t$ the transitions between steps have bounded width, that is, angular width
  $O(1/t)$.
- **A density argument (sketch).** Represent a target in $C(\bar{\mathbb B})\circ\phi$ by layers of its
  superlevel sets. Each layer needs a PL function $h$ with $h\ge1$ on $\phi^{-1}(A)$ and $h\le-1$ on
  $\phi^{-1}(C)$, for disjoint compact sets $A,C\subseteq\bar{\mathbb B}$. Such an $h$ can be built from a fine
  polyhedral fan, with transitions in slabs of bounded width inside neutral cones, and every PL function is a
  ReLU network.
- **Conclusion.** I believe span$\{\tanh\circ h\}$ is dense in $C(\bar{\mathbb B})\circ\phi$ in the sup norm
  on $\mathbb R^{d_v}$, but I have not checked the details. If so, compactification is a convenience: it gives a
  one-line proof and gives each finite network continuous profiles. It is **not a necessity**. The ingredient
  that *is* necessary, by Prop 2, is the exact $-\beta\log(1+|v|)$ feature. I suggest the paper say this
  instead.

**Gaps that remain.**

1. ~~**(M) for GARCH.**~~ Closed by the density Breiman lemma (§8).
2. **SV with the observed past** is not checked.
3. **Skewed noise globally in $u$** (Section 7.5) is open.
4. **ReLU encoders for (E).** Lemma 8 is proved for compactified past encoders only.
5. **Rates**, that is how large $d_z$ and $K$ must be, are untouched. Check 5 suggests $K$ stays small.
6. **The converse of Prop 5** is only sketched.

**Proposed statement for the paper (replacing Parts 1–3 of the scope).**

> *Let the data have unbounded pasts.*
>
> (a) *For the score $-\beta\log(1+|v|)+\langle\tilde f(u),\tilde g(v/(1+|v|))\rangle$, $d_H$-universality on
> every compact set of pasts holds **if and only if** $\log r$ is tail-regular there with $\beta$ exactly
> representable (Thm 3). It then controls every event's over-forecast factor, KL, the energy distance and the
> bank ESS (Lemma 1), and the full one-way loss (Cor 3.1). If the ray conditions are weakened to
> $o(\log|v|)$, the result degrades to tail-index control and no more (Prop 5).*
>
> (b) *For location–scale data with log-regular noise, sums of two-tower Student-$t$ kernels are
> $d_H$-universal **globally** on $\mathbb R^{d_u}\times\mathbb R^{d_v}$, for all four losses (Thm 9).*
>
> (c) *Saturating, coercive and unbounded scores are at infinite Hilbert distance whenever $\beta(u)>0$, with
> the explicit rates of Prop 6. Here $\beta=(n-\alpha)_+$ in location–scale data, so $\beta>0$ for every
> GARCH(1,1)-$t$ (Prop 10). Bounded pasts force $\beta=0$ on a set of positive probability (Prop 4), so the
> separation is a phenomenon of unbounded pasts.*

---

## 10. The GARCH experiment: representing the tail versus learning it

`test_bed/analysis/garch_tail.py` trains six scores with one-way InfoNCE on GARCH(1,1)-$t_6$
($a=0.08$, $b=0.90$, $\omega=0.02$; $\alpha=4.29$, $\beta=1.71$), past $(v_{t-1},\sigma_{t-1})$, three seeds
with a fresh $2\times10^6$-step series each, and evaluates $\varrho_t$ at the population level against the
exact marginal. The results and their discussion are in `main.tex`, Section 6.9 (Fig. `garch_tail.pdf`,
Table `tab:garch`). In short:

- Saturating scores (cosine, $\tanh$) over-forecast extremes with a slope close to $t^{1.71}$; $L^2$
  under-forecasts by many orders of magnitude.
- With a free future-only residual, neither the log-tail family nor the Student-$t$ kernels learn the decay
  rate. All scores reach a KL of order $10^{-4}$, so the loss cannot tell them apart (Prop 3.5).
- Diagnostics that did not help: 8192 extra marginal negatives per step; a ten times larger learning rate
  for the scalar tail parameters.
- Tying the future-only part to a pre-fitted marginal (KDE in the bulk, Pareto tail with the Hill index at
  $k=\sqrt N$) recovers the decay rate to within the error of the Hill estimate, and keeps $\varrho_t$ near
  1 out to $t=50$.

