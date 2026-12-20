"""Audit UTC alignment and noise in the overlapping continental references.

Use a 3-hour window when possible. Search both hours around zero in case
of a daylight-saving error, then check every six-hour subinterval at zero.
Positive offsets mean the same fluctuation appears later in the month file.
No media observations are used to choose a reference.
"""
from datetime import timedelta
import argparse
from pathlib import Path
import json

import numpy as np
from scipy import ndimage, signal

from archive import months, DEFAULT


def valid(y):
    return (y >= -500) & (y <= 500)


def coherence(x, y, radius):
    y = y[radius:-radius].astype('d')
    y -= y.mean()
    w = len(y)
    def sums(z):
        prefix = np.r_[0., np.cumsum(z, dtype='d')]
        return prefix[w:]-prefix[:-w]
    power = sums(x*x)-sums(x)**2/w
    numerator = signal.correlate(x, y, mode='valid', method='fft')
    z = numerator / np.maximum(np.sqrt((y@y)*np.maximum(0., power)), 1.e-6)
    i = int(z.argmax())
    return i-radius, round(float(z[i]), 6), round(float(z[radius]), 6)


def high_frequency(y, use):
    pairs = use[1:] & use[:-1]
    d = np.diff(y)[pairs]
    return dict(repeats=round(float(np.mean(d==0)), 4), step=round(float(d.std()), 4))


def audit_day(a, b):
    ok = valid(a) & valid(b)
    result = dict(valid=int(ok.sum()))
    if ok.sum() < 3600:
        return result
    result.update(monthly=high_frequency(a, ok), daily=high_frequency(b, ok))
    edges = np.flatnonzero(np.diff(np.r_[False, ok, False])).reshape(-1, 2)
    L, R = edges[int(np.argmax(np.diff(edges, axis=1)))]
    length = int(R-L)
    result.update(longest=length)
    radius = min(7204, length//4)
    if radius >= 900:
        x, y = [v[L:R].astype('d') for v in (a, b)]
        lag, fit, zero = coherence(x, y, radius)
        smoothed, r, base = coherence(ndimage.gaussian_filter1d(x,5),
                                       ndimage.gaussian_filter1d(y,5), radius)
        result.update(lag=lag, fit=fit, zero=zero, smooth_lag=smoothed,
                      smooth_fit=r, smooth_zero=base)
    parts = []
    for k in range(0, len(ok), 21600):
        take = np.flatnonzero(ok[k:k+21600])+k
        if len(take) < 3600:
            parts.append(None)
            continue
        x, y = [v[take].astype('d') for v in (a, b)]
        xx, yy = [ndimage.gaussian_filter1d(v, 5) for v in (x,y)]
        parts.append([round(float(np.std(xx-yy)),4), *coherence(xx,yy,12)[:2]])
    result['six_hour'] = parts
    return result


def compare(root=DEFAULT):
    for date, legacy, month, days in months('de', root, supplements=False):
        if not days or not month.exists():
            continue
        with np.load(month, allow_pickle=False) as data:
            full = data['y']
        for day,path in sorted(days):
            key = (date+timedelta(days=day-1)).strftime('%Y-%m-%d')
            with np.load(path,allow_pickle=False) as src:
                values = src['y']
            row = audit_day(full[86400*(day-1):86400*day], values)
            yield dict(day=key,**row)


def summarize(rows):
    for month in sorted(set(r['day'][:7] for r in rows)):
        group = [r for r in rows if r['day'].startswith(month) and 'lag' in r]
        if not group:
            continue
        def mid(key):
            return round(float(np.median([key(r) for r in group])),4)
        offsets = [r['smooth_lag'] for r in group]
        flagged = [r['day'] for r in group if abs(r['smooth_lag'])>8 or r['smooth_fit']<.90
                   or any(x and (abs(x[1])>9 or x[0]>7) for x in r['six_hour'])]
        print(month,len(group),'lag',min(offsets),mid(lambda r:r['smooth_lag']),max(offsets),
              'daily / monthly step',mid(lambda r:r['daily']['step']),mid(lambda r:r['monthly']['step']),
              'smoothed r',mid(lambda r:r['smooth_fit']),'review',flagged,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    collected = list(compare())
    args.output.write_text(json.dumps(collected, indent=2, allow_nan=False))
    summarize(collected)
