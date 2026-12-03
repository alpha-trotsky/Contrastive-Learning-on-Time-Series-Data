"""HTML / markdown tables of the leave-one-dataset-out results (t0lodo2_c{ctx}.json) for the brief.

Usage (from test_bed/):  python -m analysis.t0_lodo2_table [--md]
"""
import argparse
import json

from analysis.t0_data import OUT

VARIANTS = [('A_xi', 'A  power-law tail, one ξ'), ('B_gpd99', 'B  GPD tail, long-run scale'),
            ('C_shrink', "C  shrink spread (hyp. 2)"), ('D_damp+gpd99', 'D  damp + GPD tail')]
TESTS = [('btc', 'btc', 'BTC'), ('rain', 'rain', 'rain'), ('rain', 'rain_fresh', 'rain, post-release'),
         ('flow', 'flow', 'flow')]
KEYS = [('crps', 'CRPS'), ('pinball_0.999', 'q0.999'), ('logloss_0.01', '1-in-100'), ('logloss_0.001', '1-in-1000')]


def load():
    out = {}
    for c in (64, 1024):
        try:
            out[c] = json.load(open(OUT / f't0lodo2_c{c}.json'))
        except FileNotFoundError:
            pass
    return out


def cell(x, html):
    if x is None:
        return '—'
    m, lo, hi = x
    s = f'{m:+.1f}'.replace('-', '−') if html else f'{m:+.1f}'
    if abs(m) >= 1000:
        s = ('&gt;+999' if html else '>+999') if m > 0 else s
    if abs(m) < 0.05:                                   # rounds to 0.0: do not flag
        lo, hi = -1.0, 1.0
    if html:
        cls = 'good' if hi < 0 else ('bad' if lo > 0 else '')
        return f'<td class="{cls}">{s}</td>' if cls else f'<td>{s}</td>'
    return s + ('*' if (hi < 0 or lo > 0) else '')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--md', action='store_true')
    a = p.parse_args()
    R = load()
    ctxs = sorted(R)
    html = not a.md
    lines = []
    if html:
        lines.append('<table>')
        lines.append('<tr><th rowspan="2">held-out series / variant</th>' + ''.join(
            f'<th colspan="4" style="text-align:center">context {c}</th>' for c in ctxs) + '</tr>')
        lines.append('<tr>' + ''.join(f'<th>{h}</th>' for _ in ctxs for _, h in KEYS) + '</tr>')
    else:
        lines.append('| held out / variant | ' + ' | '.join(f'c{c} {h}' for c in ctxs for _, h in KEYS) + ' |')
        lines.append('|' + '---|' * (1 + 4 * len(ctxs)))
    for h, tset, label in TESTS:
        par = []
        for c in ctxs:
            ch = R[c]['held_out'][h]['chosen']
            par.append(f"c{c}: ξ {ch['xi']}, γ {ch['gamma_shrink']}")
        if html:
            lines.append(f'<tr class="grp"><td colspan="{1 + 4 * len(ctxs)}">{label} '
                         f'<span class="ci">(parameters from the other two series; {"; ".join(par)})</span></td></tr>')
        else:
            lines.append(f'| **{label}** ({"; ".join(par)}) |' + ' |' * (4 * len(ctxs)))
        for v, vl in VARIANTS:
            cells = []
            for c in ctxs:
                pv = R[c]['held_out'][h]['eval'][tset]['paired_vs_shipped'][v]
                cells += [cell(pv.get(k), html) for k, _ in KEYS]
            lines.append(f'<tr><td>{vl}</td>' + ''.join(cells) + '</tr>' if html else f'| {vl} | ' + ' | '.join(cells) + ' |')
    if html:
        lines.append('</table>')
    print('\n'.join(lines))
    # fitted parameters, for the text
    for c in ctxs:
        for h, *_ in TESTS[:2] + TESTS[3:]:
            ch = R[c]['held_out'][h]['chosen']
            g = ch['gpd']
            print(f'<!-- c{c} held out {h}: xi_A {ch["xi"]} (own {ch["own_best_xi"]}), gamma_shrink {ch["gamma_shrink"]}, '
                  f'gpd99 xi {g["gpd99"]["xi"]:.2f} kappa {g["gpd99"]["kappa"]:.3f} kappa0 {g["gpd99"]["kappa0"]:.3f}, '
                  f'own_gpd99 xi {g["own_gpd99"]["xi"]:.2f} -->')


if __name__ == '__main__':
    main()
