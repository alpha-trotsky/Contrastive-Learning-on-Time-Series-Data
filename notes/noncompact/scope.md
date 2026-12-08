# Non-compact extension theorem: summary and scope

Status: plan. The proof route below is a sketch, not checked.

## One-line goal

Show that a two-tower score whose tail decays logarithmically is universal on all of $\mathbb{R}^d$, with no
truncation, and that its forecasts get the tail right, which no saturating, coercive or unbounded score can do.

## The gap it fills

- **Stuart–Wolf** prove KL universality on compact sets. On $\mathbb{R}^d$ they truncate the score to zero outside
  a ball. That gives KL universality with the wrong tail, and with a score nobody actually trains.
- **Section 4 of the note** shows the tail can't be ignored. Unbounded scores give no model, saturating scores have
  the marginal's tail, coercive scores have too light a tail. Prop 4.16 shows log-quadratic is exact, but only for
  elliptical Student-t.
- **Missing:** a positive result for general heavy-tailed data saying which architectures work on $\mathbb{R}^d$,
  in a sense that includes the tails.

## Why KL universality alone is not the right target

Stuart–Wolf already get KL universality on $\mathbb{R}^d$ with a truncated score, which has the wrong tail. That works
because KL barely charges for tail mistakes (Prop 3.5; the remark after Prop 4.4 that boundedness costs exactness but
not approximability in KL). So "log-quadratic is universal in KL on $\mathbb{R}^d$" would be true but not very
interesting. The theorem worth proving needs at least one of:

1. **Realistic architectures:** universality for untruncated two-tower scores that people actually train.
2. **The right tail:** the approximating forecasts also have the correct tail index and tail constants.

## Setting (assumptions)

- **Data class ("tail-regular" $\mu$).** $\log r$ is continuous, and along rays out to extreme futures it decays at a
  log rate with a direction-dependent limit:

  $$\log r(u,t\theta') + \beta(u)\log t \to \ell^\star(u,\theta) \quad \text{as } t\to\infty,\ \theta'\to\theta,$$

  uniformly. This is the ray-profile condition of Def 4.10, applied to the truth instead of the model. Elliptical
  Student-t satisfies it with $\beta = d_u$ (Lem 4.14).
- **Stage 1 scope:** a compact past domain and a non-compact future, with the one-way (forecasting) loss.
- **Stage 2:** both sides non-compact, and the two-way and joint losses.

## Candidate theorem (three parts)

1. **Positive result.** For every tail-regular $\mu$ and every $\varepsilon > 0$, a score of the form

   $$s(u,v) = -\beta(u)\log(1+|v|) \;+\; \Big\langle \tilde f(u),\, \tilde g\Big(\tfrac{v}{1+|v|}\Big)\Big\rangle$$

   (or the log-quadratic form, plus the same residual) satisfies $|s - \log r - c(u)| \le \varepsilon$ on all of
   $\mathbb{R}^d$.
2. **Consequences.** The normalizer $Z(u)$ is finite, $J_{v|u}^{\mathrm{KL}} \le 2\varepsilon$, and, more
   importantly, the over-forecast factor on every tail event stays within $[e^{-2\varepsilon}, e^{2\varepsilon}]$ at
   every threshold $t$. So the forecast has the correct tail index and the correct tail constants.
3. **Separation.** When $\beta > 0$, no saturating, coercive or unbounded score can keep that over-forecast factor
   bounded, whatever the encoders. This is Cor 4.15 generalized from elliptical t to the whole class. KL universality
   can't tell these architectures apart, but tail control can.

## Proof idea

- **Radial compactification.** The map $v \mapsto v/(1+|v|)$ sends $\mathbb{R}^d$ into the closed unit ball. A
  function with uniform limits along rays becomes a continuous function on the closed ball, whose boundary values are
  the ray limits.
- **Split the target.** Write $\log r = -\beta(u)\log(1+|v|) + R(u,v)$, where the residual $R$ has ray limits, so it
  is continuous on the compactified space, which is compact.
- **Apply the compact result.** Stuart–Wolf's compact universality (or standard $C^0$ universality of inner products)
  approximates $R$ uniformly within $\varepsilon$.
- **Uniform error does the rest.** If $|s - \log r| \le \varepsilon$ everywhere, then $e^s \le e^\varepsilon r$, so
  integrability, KL and tail ratios all follow directly. The $e^B$ problem disappears because the error is uniform
  everywhere, not just inside a ball.

## What the contribution is (and isn't)

- **It is:**
  - the right notion of non-compact universality for contrastive forecasters, namely tail control rather than KL
    alone;
  - the separation result showing the architectures differ in this sense;
  - a concrete design recommendation: a log-tail term plus a residual on radially compactified inputs.
- **It isn't a deep approximation result.** With the compactification trick, part 1 may turn out fairly short. That's
  good, because it's achievable, but the novelty is in the framing and the separation, not in heavy analysis. Check
  the literature on universal approximation in weighted spaces (e.g. work by Cuchiero, Schmocker and Teichmann on
  global universal approximation in weighted spaces) to position it correctly.
- **Caveat:** the architecture feeds $v/(1+|v|)$ to the residual encoder rather than raw $v$. That's a real, trainable
  design, and it doesn't truncate, but it isn't a plain MLP on raw $v$. A tanh-MLP on raw $v$ only reaches finitely
  many corner values along rays (Rem 4.19), so it can't match an arbitrary continuous $\ell^\star$. That is worth a
  remark, because it explains why the compactification is needed.

## Out of scope (for now)

- Rates, i.e. how large $d_z$ has to be.
- Finite-sample or training guarantees (Baptista: not yet).
- Optimization: whether training actually finds these scores.
- Futures with point masses, like rainfall.
- Non-uniform ray convergence.

## The genuinely open part

The interesting research question is which real data are tail-regular. Elliptical t and Gaussian scale mixtures are.
Whether stochastic-volatility or GARCH-type processes have a log-decay rate $\beta$ (and what it equals) is unknown.
That's the third open question in the note's conclusion, and answering it is what would make the theorem cover data
quants actually use.
