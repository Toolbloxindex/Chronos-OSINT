"""Estimate the WETI recorder clock against overlapping electrical evidence.

This step uses two sets of *reference* measurements and no media, scores
or clip labels. One-second bins remain missing unless actually observed.
All comparisons take place before installing any extension.
"""
from functools import lru_cache
from pathlib import Path
import argparse
import json

import numpy as np
from scipy import signal, ndimage as ndi

from bank import utc, epoch, DAY
from archive import DEFAULT, months, segment
from grids import DATA, BAD, month_len
from flensburg import CACHE, gaps, adjacent

WIDTH = 7200
LOW = -8100
HIGH = 900


def valid(y):
    return (y >= -500) & (y <= 500)


@lru_cache(maxsize=1)
def source_blocks():
    return [(epoch(t), (t, legacy, month, days))
            for t, legacy, month, days in months('de', DEFAULT, supplements=False) if 2015 <= t.year <= 2022]


@lru_cache(maxsize=4)
def raw_month(desc):
    t, legacy, month, days = dict(source_blocks())[desc]
    return segment(t, legacy, month, days)


def trusted(a, b):
    ref = np.full(b-a, BAD, dtype=np.int16)
    for t, desc in source_blocks():
        if t >= b:
            break
        date = desc[0]
        end = t+month_len(date.year, date.month)
        if end <= a:
            continue
        i, j = max(a, t), min(b, end)
        ref[i-a:j-a] = raw_month(t)[i-t:j-t]
    return ref


def joined(a, b, folder=CACHE):
    out = np.full(b-a, BAD, dtype=np.int16)
    for path in sorted(folder.glob('????-??.*.npz')):
        if path.name[:7] < str(utc(a))[:7] or path.name[:7] > str(utc(b))[:7]:
            continue
        with np.load(path, allow_pickle=False) as z:
            start, end = int(z['start']), int(z['end'])
            i, j = max(start, a), min(end, b)
            if j <= i:
                continue
            y = z['y'][i-start:j-start]
        part = out[i-a:j-a]
        conflict = valid(y) & valid(part) & (np.abs(y.astype(float)-part) > 2)
        if conflict.any():
            raise ValueError(f'Inconsistent overlapping Flensburg files at {utc(i)}')
        active = valid(y)
        part[active] = y[active]
    return out


def align(q, x, begin, lo=LOW):
    """Masked normalized correlation and a separate high-pass check."""
    coverage = valid(q)
    if coverage.sum() < 2350 or valid(x).sum() < 2350:
        return None
    mask = valid(x).astype(float)
    ref = np.where(mask, x, 0).astype(float)
    y = np.where(coverage, q-np.mean(q[coverage]), 0.)
    w = coverage.astype(float)
    n = len(q)

    def products(a, b):
        return signal.correlate(a, b, 'valid', method='fft')

    num = products(mask, w).clip(1.)
    sy, sx = products(mask, y), products(ref, w)
    xy = products(ref, y)-sx*sy/num
    vx = products(ref**2, w)-sx**2/num
    vy = products(mask, y**2)-sy**2/num
    cc = xy/np.sqrt((vx*vy).clip(1.))
    cc[(num < 2300) | (vx < 6*num) | (vy < 6*num)] = -1.
    i = int(cc.argmax())
    if not 0 < i < len(cc)-1 or cc[i] < .95:
        return None
    alt = float(cc[np.abs(np.arange(len(cc))-i) > 100].max(initial=-1.))
    use = coverage & (mask[i:i+n] > 0)
    # Compute changes of measurements on the same uninterrupted seconds.
    ix = np.flatnonzero(use)
    smooth = ndi.minimum_filter1d(use.astype('u1'), size=13, mode='constant') > 0
    if smooth.sum() < 1300:
        return None
    def changes(v):
        return ndi.gaussian_filter1d(v.astype(float), 1.5, order=1)[smooth]
    diff = np.corrcoef(changes(q), changes(x[i:i+n]))[0, 1]
    if not np.isfinite(diff) or diff < .48 or cc[i]-alt < .04:
        return None
    sub = .5*(cc[i+1]-cc[i-1])/max(1.e-9, 2*cc[i]-cc[i+1]-cc[i-1])
    return dict(local=int(begin+np.median(ix)), lag=round(float(lo+i+sub), 3),
                fit=round(float(cc[i]), 5), change=round(float(diff), 4),
                alternative=round(alt, 5), measured=len(ix))


def anchors(a, b, local, width=WIDTH):
    ref = trusted(a+LOW, b+HIGH)
    points = []
    for i in range(0, b-a, width):
        q = local[i:i+width]
        x = ref[i:i+len(q)+HIGH-LOW]
        match = align(q, x, a+i)
        if match:
            points.append(match)
    return points


def examine(gap, padding=2*DAY):
    start, end = gap
    a, b = start-padding, end+padding
    local = joined(a, b)
    points = anchors(a, b, local)
    before = [p for p in points if p['local']+p['lag'] < start]
    after = [p for p in points if p['local']+p['lag'] >= end]
    return dict(start=start, end=end, found=int(valid(local[padding:-padding]).sum()),
                before=before, after=after)


def text(row):
    def fmt(p):
        return f"{p['lag']:.1f}"
    x, y = row['before'], row['after']
    label = str(utc(row['start']))[:16]
    print(label, round((row['end']-row['start'])/DAY, 2), round(row['found']/DAY, 2),
          len(x), ' '.join(map(fmt, x[-4:])), '|', len(y), ' '.join(map(fmt, y[:4])), flush=True)


def inspect(holes, path):
    rows = []
    for gap in holes:
        row = examine(gap)
        rows.append(row)
        text(row)
    path.write_text(json.dumps(rows, indent=2))
    return rows


def clock_model(row):
    """Require several distinct electrical alignments on BOTH sides.

    Neither wall-clock labels nor the assumed time zone can substitute for
    these anchors. Reject apparent clock resets. Interpolate the offset of
    the recorder clock only. Do not interpolate a frequency measurement.
    """
    a, b = row['before'][-5:], row['after'][:5]
    if len(a) < 3 or len(b) < 3:
        return None
    points = []
    slopes = []
    for anchors in (a, b):
        x = np.array([p['local'] for p in anchors])
        y = np.array([p['lag'] for p in anchors])
        if (np.ptp(x) < 3*3600 or np.ptp(y) > 2.5
                or np.median([p['fit'] for p in anchors]) < .968):
            return None
        points.append((int(np.median(x)), round(float(np.median(y)), 3)))
        # A drift near three seconds per day is consistent in several
        # years. Estimate it independently on each side of the outage.
        slopes.append(float(np.polyfit((x-x[0])/DAY, y, 1)[0]))
    (t, u), (v, w) = points
    if (t >= v or v-t > 36*DAY
            or row['start']-t-u > 2.1*DAY or v+w-row['end'] > 2.1*DAY):
        return None
    if abs(w-u) <= 3.+1.8*(v-t)/DAY:
        return points
    elapsed = (v-t)/DAY
    drift = np.mean(slopes)
    if (len(a) < 5 or len(b) < 5 or elapsed > 7 or
            abs(drift) > 3.6 or abs(slopes[0]-slopes[1]) > .6):
        return None
    disagreement = (w-u)-drift*elapsed
    if abs(disagreement) < 1.5:
        return points
    # A reset can be localized only when a *single* large interruption
    # separates two otherwise continuous runs. The transition stays
    # missing. No model is fitted across an ambiguous clock jump.
    if not -180 < disagreement < -15:
        return None
    missing = adjacent(~valid(joined(t, v)))
    big = [(t+int(i), t+int(j)) for i, j in missing if j-i >= 30]
    if len(big) != 1:
        return None
    first, last = big[0]
    left = round(float(u+drift*(first-t)/DAY), 3)
    right = round(float(w-drift*(v-last)/DAY), 3)
    if (last+right-first-left < 45 or first+left <= row['start']
            or last+right >= row['end']):
        return None
    points.insert(1, (first, left))
    points.insert(2, (last, right))
    return points


def aligned(row, points):
    start, end = row['start'], row['end']
    first, last = start-HIGH, end-LOW
    raw = joined(first, last)
    ix = np.flatnonzero(valid(raw))
    clock = ix+first
    shift = np.interp(clock, *zip(*points))
    dest = clock+np.rint(shift).astype('i8')-start
    # Break both sides of each sensor switch. No query can straddle it.
    keep = (dest >= 5) & (dest < end-start-5)
    use = dest[keep]
    out = np.full(end-start, BAD, dtype='i2')
    out[use] = raw[ix[keep]]
    out[use[:-1][np.diff(use) == 0]] = BAD
    out[valid(trusted(start, end))] = BAD
    return out


def install(rows, folder=DATA/'weti'):
    folder.mkdir(exist_ok=True, parents=True)
    additions, provenance = {}, []
    for row in rows:
        points = clock_model(row)
        if not points or row['found'] < 600:
            continue
        y = aligned(row, points)
        n = int(valid(y).sum())
        if n < 600:
            continue
        start = row['start']
        provenance.append(dict(start=start, end=row['end'], measured=n, anchors=points,
                               source='WETI', source_url='https://doi.org/10.17605/OSF.IO/JBK82'))
        i = 0
        while i < len(y):
            date = utc(start+i)
            origin = epoch(date.replace(day=1, hour=0, minute=0, second=0))
            key = date.strftime('%Y-%m')
            size = month_len(date.year, date.month)
            j = start+i-origin
            take = min(len(y)-i, size-j)
            if key not in additions:
                additions[key] = np.full(size, BAD, dtype='i2')
            additions[key][j:j+take] = y[i:i+take]
            i += take
    for key, y in additions.items():
        path = folder/(key+'.npz')
        tmp = path.with_suffix('.tmp')
        if not valid(y).any():
            continue
        if path.exists():
            with np.load(path, allow_pickle=False) as old:
                z = old['y']
            if np.any(valid(z) & (z != y)):
                raise ValueError(f'The new extension conflicts with existing data for {key}.')
        with tmp.open('wb') as f:
            np.savez_compressed(f, y=y, valid=int(valid(y).sum()),
                                source='https://doi.org/10.17605/OSF.IO/JBK82')
        tmp.replace(path)
    dest = folder/'intervals.json'
    tmp = dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(provenance, indent=2))
    tmp.replace(dest)
    total = sum(v['measured'] for v in provenance)
    print(len(provenance), 'supported intervals,', total, 'additional measured seconds.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--diagnostics', type=Path, default=CACHE/'anchors.json')
    p.add_argument('--through', type=int, default=2022)
    p.add_argument('--install', action='store_true')
    args = p.parse_args()
    holes = [k for k in gaps() if utc(k[0]).year <= args.through]
    audit = inspect(holes, args.diagnostics)
    if args.install:
        if args.through != 2022:
            p.error('Run a complete audit before installation.')
        install(audit)
