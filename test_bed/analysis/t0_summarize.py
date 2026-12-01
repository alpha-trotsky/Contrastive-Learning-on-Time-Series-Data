"""Tables and figures for docs/t0_report.md from results/t0_report/.

Usage (from test_bed/):  python -m analysis.t0_summarize
Writes results/t0_report/tables.md, results/t0_report/summary.json and
docs/figs/t0_*.png.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from analysis.t0_data import OUT

DOCS = Path('../docs/figs')
DATA = ['btc', 'rain', 'flow', 'rain_fresh']
TITLE = {'btc': 'BTC/USDT 1-min returns', 'rain': 'Jena 10-min rain (2021-07..2025-12)',
         'flow': 'Peachtree Creek 15-min discharge', 'rain_fresh': 'Jena 10-min rain, post-release (2026-10..2026-12)'}
COMP = [('raw_full_tk-oneway_kl_mlp', 'contrastive MLP, Student-t, one-way'),
        ('raw_full_tk-oneway_hyb10_mlp', 'contrastive MLP, Student-t, one-way + bank energy'),
        ('raw_full_l2-joint_kl_mlp', 'contrastive MLP, L2, joint'),
        ('raw_full_tk2-oneway_kl_linear', 'contrastive linear, log-quadratic, one-way')]
HYB = [('raw_hyb', 'raw past (control)'), ('t0ac64_hyb', 't0 embedding, ctx 64 (a)'),
       ('t0bc64_hyb', 't0 emb. + scale, ctx 64 (b)'), ('t0ac1024_hyb', 't0 embedding, ctx 1024 (a)'),
       ('t0bc1024_hyb', 't0 emb. + scale, ctx 1024 (b)')]
# reference categorical slots (light mode), fixed order; climatology in neutral gray
C = {'clim': '#8c8c8c', 't0_64': '#257de0', 't0_1024': '#f47230', 'bank': '#00b894', 'hyb_a': '#f2a600', 'hyb_b': '#ee7fac'}


def load_cl():
    runs = defaultdict(list)
    for f in sorted(OUT.glob('cl_*.json')):
        r = json.load(open(f))
        key = r['tag'][3:].rsplit('_s', 1)[0]           # strip 'cl_' and seed
        runs[key].append(r)
    return runs


def ms(x):
    x = [v for v in x if v is not None and np.isfinite(v)]
    if not x:
        return None, None
    return float(np.mean(x)), (float(np.std(x, ddof=1)) if len(x) > 1 else None)


def fmt(m, s=None, d=1, signed=True):
    if m is None:
        return '—'
    t = f'{m:+.{d}f}' if signed else f'{m:.{d}f}'
    return t + (f' ± {s:.{d}f}' if s is not None else '')


def cl_stats(runs, key, test):
    rs = [r['eval'][test] for r in runs.get(key, []) if test in r['eval']]
    if not rs:
        return None
    g = lambda k: ms([r.get(k) for r in rs])
    out = {k: g(k) for k in ('crps_skill_pct', 'es_vs_clim_pct', 'size_spearman', 'size_ratio')}
    for p in ('0.01', '0.001'):
        out[f'calib_{p}'] = ms([r[f'p_exc_mean_{p}'] / max(r[f'freq_test_{p}'], 1e-12) for r in rs])
    out['n'] = len(rs)
    out['size_bins'] = rs[0]['size_bins']
    out['crps_by_step'] = np.mean([r['crps_by_step'] for r in rs], 0).tolist()
    return out


def t0_stats(data, ctx):
    f = OUT / f't0_{data}_c{ctx}.json'
    if not f.exists():
        return None
    r = json.load(open(f))
    one = lambda k: (r.get(k), None)
    out = {'crps_skill_pct': one('crps_skill_pct'), 'es_vs_clim_pct': one('es_schaake_vs_clim_pct'),
           'es_indep_vs_clim_pct': one('es_indep_vs_clim_pct'), 'es_comon_vs_clim_pct': one('es_comon_vs_clim_pct'),
           'size_spearman': one('size_spearman'), 'size_ratio': one('size_ratio'), 'n': 1,
           'size_bins': r['size_bins'], 'crps_by_step': r['crps_by_step'], 'coverage': r['coverage'],
           'clim': r['clim'], 'clim_size_bins': r['clim_size_bins'], 'range_test': r['range_test'],
           'n_test': r['n_test'], 'thr': r['thr'], 'frac_ctx_missing': r['frac_ctx_missing']}
    for p in ('0.01', '0.001'):
        out[f'calib_{p}'] = (r[f'p_exc_mean_{p}'] / max(r[f'freq_test_{p}'], 1e-12), None)
        out[f'n_exc_{p}'] = r[f'n_exc_test_{p}']
        out[f'freq_{p}'] = r[f'freq_test_{p}']
    return out


def row(label, s, es_note=''):
    if s is None:
        return f'| {label} | — | — | — | — | — | — |'
    return (f"| {label} | {fmt(*s['crps_skill_pct'])} | {fmt(*s['es_vs_clim_pct'])}{es_note} | "
            f"{fmt(*s['size_spearman'], d=2, signed=False)} | {fmt(*s['size_ratio'], d=2, signed=False)} | "
            f"{fmt(*s['calib_0.01'], d=2, signed=False)} | {fmt(*s['calib_0.001'], d=2, signed=False)} |")


HEAD = ('| model | CRPS skill vs clim. (%, ↑) | 16-step energy vs clim. (%, ↓) | size ρ (↑) | size ratio (1 = right) '
        '| tail calib. p=10⁻² (1 = right) | tail calib. p=10⁻³ |\n|---|---|---|---|---|---|---|')


def main():
    runs = load_cl()
    lines, summary = [], {}
    for data in DATA:
        z = t0_stats(data, 64) or t0_stats(data, 1024)
        if z is None:
            continue
        clim = z['clim']
        lines += [f"\n### {TITLE[data]}\n",
                  f"Test windows: {z['n_test']} ({z['range_test'][0][:10]} .. {z['range_test'][1][:10]}); "
                  f"exceedances in the test set: {z['n_exc_0.01']} step-values at p=10⁻² "
                  f"(test frequency {z['freq_0.01'] / 1e-2:.2f}·p), {z['n_exc_0.001']} at p=10⁻³ "
                  f"({z['freq_0.001'] / 1e-3:.2f}·p).\n", HEAD]
        cs = {'crps_skill_pct': (0.0, None), 'es_vs_clim_pct': (0.0, None), 'size_spearman': (None, None),
              'size_ratio': (clim['size_ratio'], None),
              'calib_0.01': (clim['p_exc_mean_0.01'] / max(clim['freq_test_0.01'], 1e-12), None),
              'calib_0.001': (clim['p_exc_mean_0.001'] / max(clim['freq_test_0.001'], 1e-12), None)}
        lines.append(row('climatology (unweighted bank)', cs))
        t64, t1024 = t0_stats(data, 64), t0_stats(data, 1024)
        lines.append(row('t0-gamma zero-shot, ctx 64', t64, '†'))
        lines.append(row('t0-gamma zero-shot, ctx 1024', t1024, '†'))
        base = 'rain' if data == 'rain_fresh' else data
        for key, lab in COMP:
            lines.append(row(lab, cl_stats(runs, f'{base}_{key}', data)))
        lines.append('\n† t0 has no joint paths; its energy score uses the Schaake shuffle (rank dependence of random bank futures). '
                     'Independent / comonotone steps: ' + ', '.join(
                         f"ctx {c}: {fmt(t['es_indep_vs_clim_pct'][0])} / {fmt(t['es_comon_vs_clim_pct'][0])}"
                         for c, t in ((64, t64), (1024, t1024)) if t) + '.')
        # hybrids
        lines += [f'\n**t0 as a frozen past encoder** (Student-t kernel, one-way loss; {TITLE[data]})\n', HEAD]
        for tr, trl in (('kl', 'KL'), ('hyb10', 'KL + bank energy')):
            for key, lab in HYB:
                lines.append(row(f'{lab}, {trl}', cl_stats(runs, f'{base}_{key}_tk-oneway_{tr}_mlp', data)))
        summary[data] = {'t0_64': t64, 't0_1024': t1024, 'clim': clim,
                         'comp': {k: cl_stats(runs, f'{base}_{k}', data) for k, _ in COMP},
                         'hyb': {f'{k}_{tr}': cl_stats(runs, f'{base}_{k}_tk-oneway_{tr}_mlp', data)
                                 for k, _ in HYB for tr in ('kl', 'hyb10')}}
    # probes
    lines.append('\n### Linear probe of the future\'s size\n\n| data | test set | feature set | R² of log size | size ρ |\n|---|---|---|---|---|')
    for data in ('btc', 'rain', 'flow'):
        f = OUT / f'probe_{data}.json'
        if not f.exists():
            continue
        pr = json.load(open(f))
        summary.setdefault('probe', {})[data] = pr
        for test in [k for k in pr if k != 'c']:
            for k, v in pr[test].items():
                if v:
                    lines.append(f"| {data} | {test} | {k} | {v['R2_log_size']:+.3f} | {v['size_spearman']:.3f} |")
    lines += tail_section(summary)
    lines += knot_section(summary)
    (OUT / 'tables.md').write_text('\n'.join(lines) + '\n')
    json.dump(summary, open(OUT / 'summary.json', 'w'), indent=1, default=float)
    figures(summary)
    print((OUT / 'tables.md').read_text())


def tail_section(summary):
    f = OUT / 't0tail_selection.json'
    if not f.exists():
        return []
    sel = json.load(open(f))
    summary['tail_selection'] = sel
    out = ['\n### Power-law tail fix (variant chosen on bank-period validation; % change vs t0 as shipped, 95% block-bootstrap CI)\n',
           '| data | ctx | chosen | test set | CRPS | pinball q0.999 | exceedance log loss p=10⁻² | p=10⁻³ |', '|---|---|---|---|---|---|---|---|']
    for key, r in sel.items():
        data, c = key.rsplit('_c', 1)
        for t, ev in r['test'].items():
            pv = ev['paired_vs_shipped']
            cell = lambda k: '0 (unchanged)' if pv is None else f"{pv[k][0]:+.1f} [{pv[k][1]:+.1f}, {pv[k][2]:+.1f}]"
            out.append(f"| {data} | {c} | {r['choice']} | {t} | {cell('crps')} | {cell('pinball_0.999')} | "
                       f"{cell('logloss_0.01')} | {cell('logloss_0.001')} |")
    # fitted shapes
    out += ['\nFitted GPD shape xi of the upper tail (all fit windows; xi > 0 is a power law with tail index 1/xi):\n',
            '| data | ctx | gpd99 | gpd95 | gpd90 |', '|---|---|---|---|---|']
    for data in ('btc', 'rain', 'flow'):
        for c in (64, 1024):
            g = OUT / f't0tail_{data}_c{c}.json'
            if g.exists():
                pr = json.load(open(g))['params']
                out.append(f'| {data} | {c} | ' + ' | '.join(f"{pr[v]['upper']['xi']:.2f}" if pr[v]['upper']['ok'] else '—'
                                                          for v in ('gpd99', 'gpd95', 'gpd90')) + ' |')
    return out


def knot_section(summary):
    """How often the outcome exceeds t0's q0.95 / q0.99 knots, by size of the past (nominal 5% / 1%)."""
    from analysis.t0_data import long_context, prepare
    out = ['\n### Calibration of t0\'s upper knots by size of the past (share of outcomes above q0.95 / q0.99; nominal 5% / 1%)\n',
           '| data | ctx | ' + ' | '.join(['dry past', 'small past', 'mid past', 'large past']) + ' |', '|---|---|---|---|---|---|']
    res = {}
    for name in ('btc', 'rain', 'flow', 'rain_fresh'):
        if not (OUT / f't0_{name}_c64_quantiles.npz').exists():
            continue
        dd = prepare(name)
        pm = (long_context(dd, dd['f_test'], dd['P']) ** 2).mean(1)
        y = dd['v_test'].numpy()
        pos = pm[pm > 0]
        t1, t2 = np.quantile(pos, [1 / 3, 2 / 3])
        groups = [('dry', pm == 0), ('small', (pm > 0) & (pm <= t1)), ('mid', (pm > t1) & (pm <= t2)), ('large', pm > t2)]
        for c in (64, 1024):
            f = OUT / f't0_{name}_c{c}_quantiles.npz'
            if not f.exists():
                continue
            z = np.load(f)
            lv, q = z['levels'], z['q']
            j99, j95 = int(np.argmin(abs(lv - 0.99))), int(np.argmin(abs(lv - 0.95)))
            cells, rr = [], {}
            for g, m in groups:
                if m.sum() == 0:
                    cells.append('—'); continue
                e95, e99 = (y[m] > q[m][..., j95]).mean(), (y[m] > q[m][..., j99]).mean()
                rr[g] = {'n': int(m.sum()), 'above_q95': float(e95), 'above_q99': float(e99)}
                cells.append(f'{100 * e95:.1f}% / {100 * e99:.2f}% (n={int(m.sum())})')
            res[f'{name}_c{c}'] = rr
            out.append(f'| {name} | {c} | ' + ' | '.join(cells) + ' |')
    summary['knots'] = res
    return out


def best_bank(summary, data):
    comp = {k: v for k, v in summary[data]['comp'].items() if v}
    if not comp:
        return None, None
    k = max(comp, key=lambda k: comp[k]['crps_skill_pct'][0])
    return k, comp[k]


def figures(summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    DOCS.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.edgecolor': '#9c9c9c', 'axes.labelcolor': '#333333', 'xtick.color': '#666666',
                         'ytick.color': '#666666', 'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.6})
    names = dict(COMP)
    # 1. size calibration: forecast vs realised future mean square, by decile of the past mean square
    ds = [d for d in DATA if d in summary]
    fig, axs = plt.subplots(1, len(ds), figsize=(3.3 * len(ds), 3.4), squeeze=False)
    for ax, data in zip(axs[0], ds):
        S = summary[data]
        series = [('climatology', S['t0_64']['clim_size_bins'] if S['t0_64'] else None, C['clim']),
                  ('t0, ctx 64', S['t0_64'] and S['t0_64']['size_bins'], C['t0_64']),
                  ('t0, ctx 1024', S['t0_1024'] and S['t0_1024']['size_bins'], C['t0_1024'])]
        bk, bs = best_bank(summary, data)
        if bs:
            series.append(('best contrastive', bs['size_bins'], C['bank']))
        allv = []
        for lab, bins, col in series:
            if not bins:
                continue
            x = [b['realised'] for b in bins]
            y = [b['forecast'] for b in bins]
            allv += x + y
            ax.plot(x, y, '-o', color=col, lw=2, ms=4, label=lab)
        real = [b['realised'] for _, bins, _ in series if bins for b in bins]
        lo, hi = min(real) / 3, max(allv) * 1.5
        ax.plot([lo, hi], [lo, hi], color='#bdbdbd', lw=1, ls='--', zorder=0)
        ax.set_ylim(lo, hi)
        ax.set_xscale('log'); ax.set_yscale('log')
        ax.set_title(TITLE[data].split(' (')[0].replace(', post-release', '\npost-release'), fontsize=9, color='#191919')
        ax.set_xlabel('realised future mean square')
        if ax is axs[0][0]:
            ax.set_ylabel('forecast future mean square')
    axs[0][0].legend(frameon=False, fontsize=8, loc='upper left')
    fig.suptitle('Does the forecast get the size of the future right? (bins = deciles of the past mean square; diagonal = calibrated)',
                 fontsize=9, color='#333333')
    fig.tight_layout()
    fig.savefig(DOCS / 't0_size_calibration.png', dpi=200)
    plt.close(fig)
    # 2. CRPS skill per horizon step
    fig, axs = plt.subplots(1, len(ds), figsize=(3.3 * len(ds), 3.0), squeeze=False)
    for ax, data in zip(axs[0], ds):
        S = summary[data]
        cl = np.array(S['clim']['crps_by_step'])
        h = np.arange(1, len(cl) + 1)
        for lab, s, col in (('t0, ctx 64', S['t0_64'], C['t0_64']), ('t0, ctx 1024', S['t0_1024'], C['t0_1024']),
                            ('best contrastive', best_bank(summary, data)[1], C['bank'])):
            if s:
                ax.plot(h, 100 * (1 - np.array(s['crps_by_step']) / cl), color=col, lw=2, label=lab)
        ax.axhline(0, color='#8c8c8c', lw=1)
        ax.set_title(TITLE[data].split(' (')[0].replace(', post-release', '\npost-release'), fontsize=9, color='#191919')
        ax.set_xlabel('horizon step')
        if ax is axs[0][0]:
            ax.set_ylabel('CRPS skill vs climatology (%)')
    axs[0][0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(DOCS / 't0_crps_by_step.png', dpi=200)
    plt.close(fig)
    # 3. tail fix: % change vs shipped with 95% CIs, minimal fix (gpd99) and the validated choice
    sel = summary.get('tail_selection')
    if sel:
        rows = []
        for key, r in sel.items():
            data, c = key.rsplit('_c', 1)
            tr = json.load(open(OUT / f't0tail_{data}_c{c}.json'))
            for t, ev in tr['eval'].items():
                short = {'btc': 'BTC', 'rain': 'Jena rain', 'flow': 'Peachtree flow', 'rain_fresh': 'Jena rain, Oct-Nov 2026'}[t]
                rows.append((f"{short} · ctx {c}",
                             ev['paired_vs_shipped']['gpd99'], ev['paired_vs_shipped'].get(r['choice']), r['choice']))
        mets = [('pinball_0.999', 'pinball loss at q0.999'), ('logloss_0.001', 'log loss of the p = 10⁻³ event')]
        fig, axs = plt.subplots(1, 2, figsize=(9.5, 0.42 * len(rows) + 1.2), sharey=True)
        yy = np.arange(len(rows))[::-1]
        for ax, (k, lab) in zip(axs, mets):
            for off, idx, col, name in ((0.15, 1, C['t0_64'], 'power-law tail beyond q0.99 (gpd99)'),
                                        (-0.15, 2, C['t0_1024'], 'tail chosen on bank-period validation')):
                for yi, row in zip(yy, rows):
                    pv = row[idx]
                    if pv is None:                    # validation kept t0 as shipped
                        ax.plot([0], [yi + off], 'o', mfc='white', mec=col, ms=5)
                        continue
                    m, lo, hi = pv[k]
                    ax.plot([lo, hi], [yi + off, yi + off], color=col, lw=2, solid_capstyle='round')
                    ax.plot([m], [yi + off], 'o', color=col, ms=5, label=name if yi == yy[0] else None)
            ax.axvline(0, color='#8c8c8c', lw=1)
            ax.set_xlabel(f'{lab}\n% change vs t0 as shipped (< 0 is better)')
            ax.set_xlim(-70, 120)
        axs[0].set_yticks(yy)
        axs[0].set_yticklabels([f"{r[0]} → {r[3]}" for r in rows], fontsize=8)
        axs[0].legend(frameon=False, fontsize=8, loc='lower left', bbox_to_anchor=(0, 1.0), ncol=2)
        fig.tight_layout()
        fig.savefig(DOCS / 't0_tailfix.png', dpi=200)
        plt.close(fig)


if __name__ == '__main__':
    main()
