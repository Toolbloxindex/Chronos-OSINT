"""Estimate cross-station covariance functions for optical matching.

Use only simultaneous grid observations. Neither media nor their timestamps
are inputs. The first 23 days of SYNC01 are reserved for these estimates,
leaving August available for experiments on unseen synchronized readings.
Sources are listed in SOURCES.md. The original, unmerged OpenENF reference
is required because the merged gallery includes Karlsruhe itself.
"""
from pathlib import Path
import argparse
import hashlib

import numpy as np
from scipy import fft, signal

from archive import open_db, NAMES, DEFAULT
from import_gps import DIGEST
from bank import parse_day, epoch, DAY

DAYS = 23


def stations(csv):
    with csv.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != DIGEST:
            raise ValueError('Expected the original SYNC01.csv.')
    raw = np.loadtxt(csv, dtype='f4', delimiter=';', skiprows=1, usecols=range(1, 9),
                     max_rows=DAYS*DAY)
    return np.where((raw[:, 1::2] == 0) & (abs(raw[:, ::2]) < 500), raw[:, ::2], np.nan)


def covariance(reference, probe, width=2048, lag=205):
    """Lagged, stationary covariance via overlapping, tapered windows."""
    w = signal.windows.hann(width, sym=False)
    span = np.array([reference, probe])
    win = np.lib.stride_tricks.sliding_window_view(span, width, axis=1)[:, ::width//2]
    ok = (abs(win) < 200).all((0, 2))
    if ok.sum() < 200:
        raise ValueError('Insufficient common measurements.')
    z = fft.rfft(w*win[:, ok, :], axis=-1)
    ps = (np.conj(z)[:, None]*z[None, :]).mean(axis=2)
    c = fft.irfft(ps, axis=-1)/(w@w)
    return c[..., np.arange(-lag, lag+1)]


def fit(measurements, archive=DEFAULT/NAMES['de']):
    start, y = open_db(archive, 'de')
    # The legacy one-second feed is approximately 2 s later than the
    # GPS campaign. This offset was measured by reference correlation.
    k = parse_day('2019-07-09')-epoch(start)+2
    r = y[k:k+DAYS*DAY].astype(float)
    return np.array([covariance(r, measurements[:DAYS*DAY, i]) for i in (0, 1, 2, 3)])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('csv', type=Path)
    p.add_argument('--archive', type=Path, default=DEFAULT/NAMES['de'])
    p.add_argument('--out', type=Path, default=Path('models/transfer.npz'))
    args = p.parse_args()
    c = fit(stations(args.csv), args.archive)
    np.savez_compressed(args.out, profiles=c)
    print(hashlib.sha256(args.out.read_bytes()).hexdigest())
