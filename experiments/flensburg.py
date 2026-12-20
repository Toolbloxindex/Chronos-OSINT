"""Reproducible, targeted Flensburg grid measurements for historical gaps.

Thiesen, Gloe & Jauch, Grid Frequency Data - WETI. CC BY 4.0,
https://doi.org/10.17605/OSF.IO/JBK82. Metadata and whole-file digests are
pinned in weti-sources.json. Ranges have local SHA-256 digests as well.
This step retains the measurement clock. A separate synchronization step
is required before the values can be used as UTC references.
"""
from pathlib import Path
from datetime import datetime
import argparse
import hashlib
import io
import json
import re
import shutil
import subprocess
import tempfile
import time

import numpy as np

from grids import BAD, month_len
from bank import epoch, utc, parse_day, DAY
from archive import months, segment

SOURCE = json.loads(Path(__file__).with_name('weti-sources.json').read_text())
CACHE = Path('research/weti')


def adjacent(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def gaps(minimum=4*3600):
    """Intervals unavailable in the original monthly archives only."""
    found = []
    for desc in months('de', supplements=False):
        begin = epoch(desc[0])
        if begin < parse_day('2016-01-01') or begin >= parse_day('2022-05-01'):
            continue
        y = segment(*desc)
        for i, j in adjacent((y < -500) | (y > 500)):
            if j-i < 1800:
                continue
            u, v = begin+int(i), begin+int(j)
            if found and u-found[-1][1] < 600:
                found[-1] = found[-1][0], v
            else:
                found.append((u, v))
    return [(u, v) for u, v in found if v-u >= minimum]


def tag_bounds(tag):
    month = datetime.strptime(tag, '%Y-%m')
    return epoch(month), month_len(month.year, month.month)


def requests(holes):
    """Start with generous collars around the historical gaps.

    Data rates vary by month. Partial ranges are never assumed to start at
    any particular time. Only timestamps in complete CSV lines count.
    """
    for tag, src in SOURCE.items():
        t, n = tag_bounds(tag)
        size = src['bytes']
        bounds = []
        for u, v in holes:
            margin = 65000 if v-u < 15*DAY else 2*DAY
            left, right = u+3600-margin-t, v+3600+margin-t
            if left >= n or right <= 0:
                continue
            a = max(0, int(size*left/n))
            b = min(size, int(size*right/n))
            if bounds and a-bounds[-1][1] < 4_000_000:
                bounds[-1] = bounds[-1][0], max(b, bounds[-1][1])
            else:
                bounds.append((a, b))
        for a, b in bounds:
            yield tag, a, b


def reduce_file(path, tag, start, stop):
    """Average measured deviations in each one-second bin on the local clock.

    A time bin normally has six or seven readings. Reject incomplete or
    duplicated bins. Any backward clock reset makes the enclosing range
    unsuitable for this single-valued clock representation.
    """
    src = SOURCE[tag]
    if path.stat().st_size != stop-start:
        raise ValueError(f'Range length mismatch for {tag}.')
    with path.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    if start == 0 and stop == src['bytes'] and digest != src['sha256']:
        raise ValueError(f'Unexpected file checksum for {tag}.')
    t0, n = tag_bounds(tag)
    year, month = map(int, tag.split('-'))
    total = np.zeros(n, dtype=float)
    count = np.zeros(n, dtype=np.int16)
    flags = np.ones(n, dtype=bool)
    last = -1.
    discontinuities = []
    with path.open('rb') as f:
        if start:
            f.readline()
        while True:
            data = f.read(8*1024*1024)
            if not data:
                break
            if data[-1:] != b'\n':
                data += f.readline()
            if stop < src['bytes'] and f.tell() == stop-start:
                data = data[:max(0, data.rfind(b'\n'))]
            if not data.strip():
                continue
            a = np.loadtxt(io.BytesIO(data), delimiter=';', ndmin=2)
            if (a.shape[1] != 7 or not np.all(a[:, 0] == year) or
                    not np.all(a[:, 1] == month) or not np.isfinite(a[:, :6]).all()):
                raise ValueError(f'Invalid measurement timestamp in {tag}.')
            ts = (a[:, 2]-1)*DAY+a[:, 3]*3600+a[:, 4]*60+a[:, 5]
            steps = np.diff(ts, prepend=last if last >= 0 else ts[0]-.164)
            if (np.any(ts < 0) or np.any(ts >= n+1) or np.any(steps < -.02)):
                raise ValueError(f'Unexpected clock reversal in {tag} at {ts[steps.argmin()]}.')
            jumps = np.flatnonzero((steps > .35) | (steps <= .02))
            for j in jumps:
                before = last if j == 0 else ts[j-1]
                flags[max(0, int(before)):int(ts[j])+1] = False
                if steps[j] >= 1 or steps[j] <= 0:
                    discontinuities.append((round(before, 2), round(float(ts[j]), 2)))
            last = ts[-1]
            raw = a[:, 6]*1000.
            valid = np.isfinite(raw) & (np.abs(raw) <= 500) & (ts < n)
            idx = ts[valid].astype(int)
            if not len(idx):
                continue
            i = idx.min()
            c = np.bincount(idx-i)
            total[i:i+len(c)] += np.bincount(idx-i, weights=raw[valid])
            count[i:i+len(c)] += c.astype(np.int16)
    keep = flags & (count >= 5) & (count <= 7)
    if keep.sum() < 60:
        raise ValueError(f'No reliable measurements in {tag}.')
    i, j = int(keep.argmax()), n-int(keep[::-1].argmax())
    x = np.full(n, BAD, dtype='<i2')
    x[keep] = np.rint(total[keep]/count[keep]).astype('<i2')
    return dict(y=x[i:j], start=t0+i, end=t0+j, origin=tag,
                source=src['url'], digest=digest, bounds=[start, stop],
                interruptions=json.dumps(discontinuities, separators=(',', ':')))


def save(path, tag, left, right, folder=CACHE):
    dest = folder/f'{tag}.{left}-{right}.npz'
    folder.mkdir(exist_ok=True, parents=True)
    table = reduce_file(path, tag, left, right)
    tmp = dest.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f, **table)
    with np.load(tmp, allow_pickle=False) as f:
        if not np.array_equal(f['y'], table['y']) or str(f['digest']) != table['digest']:
            raise ValueError('Lossless conversion check failed.')
    tmp.replace(dest)
    print(tag, str(utc(table['start']))[:19], str(utc(table['end']))[:19],
          int((table['y'] != BAD).sum()), table['digest'][:12], flush=True)


def fetch_one(tag, left, right, folder=CACHE):
    folder.mkdir(exist_ok=True, parents=True)
    src = SOURCE[tag]
    if (folder/f'{tag}.{left}-{right}.npz').exists():
        return
    if not (0 <= left < right <= src['bytes']) or not re.fullmatch(
            r'https://osf\.io/download/[A-Za-z0-9]+/', src['url']):
        raise ValueError('Unexpected source or byte range.')
    if shutil.disk_usage(folder).free < 2_550_000_000+(right-left):
        raise OSError('Low disk space.')
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        raw = Path(temp)/'source.csv'
        print('Reading', tag, left, right, flush=True)
        headers = subprocess.check_output([
            'curl', '-fsSL', '--proto', '=https', '--limit-rate', '5M',
            '--max-filesize', str(right-left), '--max-time', '1200',
            '--range', f'{left}-{right-1}', '-D', '-', '-o', str(raw), src['url']
        ], timeout=1230).lower()
        region = f"content-range: bytes {left}-{right-1}/{src['bytes']}".encode()
        if (right-left) != src['bytes'] and region not in headers:
            raise OSError('Server did not confirm the requested byte range.')
        save(raw, tag, left, right, folder)
    time.sleep(3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('months', nargs='*')
    parser.add_argument('--fetch', action='store_true')
    parser.add_argument('--manifest', type=Path)
    args = parser.parse_args()
    work = list(requests(gaps())) if not args.manifest else json.loads(args.manifest.read_text())
    if args.months:
        work = [row for row in work if row[0] in args.months]
    print(len(work), 'regions, MB', sum(b-a for _, a, b in work)//1_000_000, flush=True)
    if args.fetch:
        for tag, a, b in work:
            fetch_one(tag, a, b)
    else:
        print(json.dumps(work, indent=2))


if __name__ == '__main__':
    main()
