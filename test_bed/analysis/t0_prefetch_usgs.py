"""Pre-fill data/raw/usgs/ for modalities.heavy_real's 'flow' series.

waterservices.usgs.gov answers some yearly requests with HTTP 503 (as of
2026-12, e.g. 1990, where part of Apr-Jun 1990 fails on the server).  This
fetches the yearly files in parallel and, for a year that fails, assembles the
same yearly .rdb file from monthly and then daily requests, skipping days the
server cannot serve.  Skipped days are listed in data/raw/usgs/skipped_days.json.
heavy_real._build_flow then finds the files and does not download them again.

Usage (from test_bed/):  python -m analysis.t0_prefetch_usgs
"""
import calendar
import datetime as dt
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from modalities.heavy_real import RAW_DIR, USGS_SITE, USGS_YEARS

BASE = ('https://waterservices.usgs.gov/nwis/iv/?format=rdb&sites={site}'
        '&parameterCd=00060&startDT={a}&endDT={b}')


def get(a, b, tries=3):
    for k in range(tries):
        try:
            with urllib.request.urlopen(BASE.format(site=USGS_SITE, a=a, b=b), timeout=600) as r:
                blob = r.read()
            if blob.startswith(b'#'):
                return blob
        except Exception:
            pass
        time.sleep(3 + 5 * k)
    return None


def merge(parts):
    """Concatenate rdb files: comments + header + format row of the first, data rows of all."""
    out, header_done = [], False
    for p in parts:
        lines = p.decode('latin-1').splitlines()
        body = [ln for ln in lines if not ln.startswith('#')]
        if not body:
            continue
        if not header_done:
            out += [ln for ln in lines if ln.startswith('#')] + body[:2]
            header_done = True
        out += body[2:]
    return ('\n'.join(out) + '\n').encode('latin-1')


def year(y):
    path = RAW_DIR / 'usgs' / f'iv_{USGS_SITE}_00060_{y}.rdb'
    if path.exists() and path.stat().st_size > 0:
        return y, []
    blob = get(f'{y}-01-01', f'{y}-12-31')
    skipped = []
    if blob is None:
        parts = []
        for m in range(1, 13):
            last = calendar.monthrange(y, m)[1]
            b = get(f'{y}-{m:02d}-01', f'{y}-{m:02d}-{last}')
            if b is None:
                for d in range(1, last + 1):
                    day = dt.date(y, m, d).isoformat()
                    bd = get(day, day, tries=2)
                    if bd is None:
                        skipped.append(day)
                    else:
                        parts.append(bd)
            else:
                parts.append(b)
        blob = merge(parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.part')
    tmp.write_bytes(blob)
    tmp.replace(path)
    print(y, 'ok' if not skipped else f'skipped {len(skipped)} days', flush=True)
    return y, skipped


def main():
    with ThreadPoolExecutor(4) as ex:
        res = list(ex.map(year, USGS_YEARS))
    skipped = {y: s for y, s in res if s}
    f = RAW_DIR / 'usgs' / 'skipped_days.json'
    old = json.load(open(f)) if f.exists() else {}
    old.update({str(k): v for k, v in skipped.items()})
    json.dump(old, open(f, 'w'), indent=1)
    print('skipped days:', {k: len(v) for k, v in old.items()})


if __name__ == '__main__':
    main()
