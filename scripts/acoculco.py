"""Reproduce the Acoculco study month from six local Zenodo archives."""
import argparse
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import struct
import sys
from zipfile import ZipFile

import numpy as np
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
from grids import BAD, month_len

START = int(datetime(2018, 5, 1, tzinfo=timezone.utc).timestamp())
PAIRS = [('AC024', 'AC026'), ('AC027', 'AC028'), ('AC021', 'AC022')]
# SHA-256 of each uncompressed TEx electric field channel.
DIGESTS = {
    'AC021': 'f0bb5f46336d011de1b952e90fea80584aada44bc508d69936ef3cb4580403b5',
    'AC022': '5eaa457558dc6a5fd69da0bae1b069f4089a2f42d69c19d00e5385d6ae61e9e2',
    'AC024': '2be57aa06217f628eee15a27eba0ae31da620b4eea1c92741e152815413345bc',
    'AC026': '4e9a348e0126ea24d9c7fb158c0b9d61e38c0a7ff67d6eabc22f4369a4221e7d',
    'AC027': 'd9d4115e01c29b0094cda14781a8230ed48c4edb71f7002a59318cac0e29e581',
    'AC028': '128bd2e011c66b19d9f1cfd6fd5d029d63dac9855805bbd8f46157c58c3728eb',
}


def estimate(samples):
    """Phase advance at 60 Hz between adjacent one-second window centres."""
    band = butter(4, [59.7, 60.3], fs=128, btype='bandpass', output='sos')
    x = sosfiltfilt(band, samples)
    windows = x[:len(x)//128*128].reshape(-1, 128)
    carrier = np.exp(-2j*np.pi*60*np.arange(128)/128)
    z = windows @ carrier
    return np.angle(z[1:] * z[:-1].conj()) * (1000/(2*np.pi))


def read_station(folder, station):
    with ZipFile(folder / f'{station}_TS.zip') as source:
        member, = [i for i in source.infolist() if i.filename.endswith('_TEx_BL_128H.ats')]
        if member.file_size > 45_000_000:
            raise ValueError('Unexpected channel length')
        data = source.read(member)
    if hashlib.sha256(data).hexdigest() != DIGESTS[station]:
        raise ValueError(f'Unexpected {station} recording')
    size, version, count, rate, start = struct.unpack_from('<HHIfI', data)
    if (size, version, rate, len(data)) != (1024, 80, 128, 1024+4*count):
        raise ValueError('Unexpected ATS header')
    # The first phase difference is centred one second after the start.
    return start+1, estimate(np.frombuffer(data, '<i4', offset=size))


def combine(left, right):
    t, x = left
    s, y = right
    first = max(t, s)+10
    end = min(t+len(x), s+len(y))-10
    if end <= first:
        raise ValueError('No usable overlap')
    a, b = x[first-t:end-t], y[first-s:end-s]
    valid = (np.abs(a-b) <= 10) & (np.maximum(np.abs(a), np.abs(b)) <= 150)
    out = np.full(len(a), BAD, dtype='<i2')
    out[valid] = np.rint((a[valid]+b[valid])/2)
    return first, out, np.corrcoef(a, b)[0, 1]


def build(folder):
    y = np.full(month_len(2018, 5), BAD, dtype='<i2')
    for a, b in PAIRS:
        first, values, corr = combine(read_station(folder, a), read_station(folder, b))
        i = first - START
        if i < 0 or i+len(values) > len(y) or np.any(y[i:i+len(values)] != BAD):
            raise ValueError('Unexpected survey interval')
        y[i:i+len(values)] = values
        print(a, b, f'r={corr:.5f}', np.count_nonzero(values != BAD), 'of', len(values))
    return y


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    month = build(args.folder)
    with args.output.open('xb') as out:
        np.savez_compressed(out, y=month, source='Derived from doi:10.5281/zenodo.3802051, CC BY 4.0. See SOURCES.md.')
