"""Worker for the contrastive runs of the t0 comparison.

Any number of workers can run at once: each job is claimed with an atomic
mkdir under results/t0_report/claims/, and a job whose inputs are not ready
yet (flow data, t0 embeddings) is left for a later pass.

Usage (from test_bed/):  python -m analysis.t0_worker            # loops until every job is claimed
"""
import os
import subprocess
import sys
import time
from pathlib import Path

from analysis.t0_data import OUT

DATA = ['rain', 'btc', 'flow']
SEEDS = [0, 1]


def jobs():
    out = []
    for s in SEEDS:
        for d in DATA:
            # comparators on the full training split
            out += [f'--data {d} --score tk --loss oneway --train kl --encoder mlp --seed {s}',
                    f'--data {d} --score tk --loss oneway --train hyb --lam 10 --encoder mlp --seed {s}',
                    f'--data {d} --score l2 --loss joint --train kl --encoder mlp --seed {s}',
                    f'--data {d} --score tk2 --loss oneway --train kl --encoder linear --seed {s}']
            # raw-past control and t0 hybrids on the same N_HYB-window subset
            for tr in ('--train kl', '--train hyb --lam 10'):
                out.append(f'--data {d} --input raw --subset hyb --score tk --loss oneway {tr} --encoder mlp --seed {s}')
                for c in (64, 1024):
                    for v in ('t0a', 't0b'):
                        out.append(f'--data {d} --input {v} --ctx {c} --score tk --loss oneway {tr} --encoder mlp --seed {s}')
    return out


def ready(args):
    a = args.split()
    d = a[a.index('--data') + 1]
    if not (Path('../data') / f'{d}.npz').exists():
        return False
    if '--input' in a and a[a.index('--input') + 1].startswith('t0'):
        c = a[a.index('--ctx') + 1]
        need = [f'{d}_hyb_c{c}', f'{d}_test_c{c}'] + ([f'rain_fresh_test_c{c}'] if d == 'rain' else [])
        return all((OUT / 'emb' / f'{n}.pt').exists() for n in need)
    return True


def main():
    claims = OUT / 'claims'
    claims.mkdir(parents=True, exist_ok=True)
    log = Path('../data/logs/workers.log')
    while True:
        todo = [j for j in jobs() if not (claims / j.replace(' ', '_').replace('-', '')).exists()]
        if not todo:
            break
        ran = False
        for j in todo:
            if not ready(j):
                continue
            try:
                (claims / j.replace(' ', '_').replace('-', '')).mkdir()
            except FileExistsError:
                continue
            with open(log, 'a') as f:
                f.write(f'[{time.strftime("%H:%M:%S")} pid {os.getpid()}] start {j}\n')
                f.flush()
                rc = subprocess.call([sys.executable, '-m', 'analysis.t0_contrastive'] + j.split(), stdout=f, stderr=subprocess.STDOUT)
                f.write(f'[{time.strftime("%H:%M:%S")} pid {os.getpid()}] end rc={rc} {j}\n')
            ran = True
            break
        if not ran:
            time.sleep(60)


if __name__ == '__main__':
    main()
