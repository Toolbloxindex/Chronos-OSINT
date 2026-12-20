"""Add the 2019 continental GPS campaign at the original UTC timestamps.

Source: L. Rydin Gorjão et al., Nature Communications 11, 6362 (2020).
https://doi.org/10.1038/s41467-020-19732-7. SYNC01.csv, DE_KA, QI=0 only.
One continuous receiver avoids switching instruments at each legacy gap.
"""
import argparse
import datetime as dt
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from grids import DATA, BAD, save_month, month_len

URL = 'https://osf.io/p5xyr/download'
DIGEST = '2f81120c9057adac332cd910c92130cc1c023068940f61cd824d7e860a0bee83'
DAY = 86400


def load(path):
    checksum = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            checksum.update(chunk)
    if checksum.hexdigest() != DIGEST:
        raise ValueError('Unexpected SYNC01.csv checksum.')
    with Path(path).open('rb') as f:
        if not f.readline().startswith(b'Time;f50_DE_KA;QI_DE_KA;'):
            raise ValueError('Unknown SYNC01 format.')
        out = np.full(41*DAY, BAD, dtype=np.int16)
        start = np.datetime64('2019-07-09T00:00:00', 's')
        for d in range(41):
            data = np.loadtxt(f, delimiter=';', dtype=[('t','S19'),('y','f8'),('qi','i4')],
                              max_rows=DAY, usecols=(0, 1, 2))
            t = (data['t'].astype('datetime64[s]')-start).astype('i8')
            if not np.array_equal(t, np.arange(d*DAY, (d+1)*DAY)):
                raise ValueError('Missing or unsorted reference timestamps.')
            ok = (data['qi'] == 0) & (np.abs(data['y']) <= 500)
            out[t[ok]] = np.rint(data['y'][ok]).astype('i2')
        if f.read().strip() or np.any(out == BAD):
            raise ValueError('Unexpected changes in SYNC01 availability.')
    return out


def install(path, folder=DATA):
    data = load(path)
    for m, left, offset, n in [(7, 8, 0, 23), (8, 0, 23, 18)]:
        out = np.full(month_len(2019, m), BAD, dtype='i2')
        out[left*DAY:(left+n)*DAY] = data[offset*DAY:(offset+n)*DAY]
        dest = folder/'de'/f'2019-{m:02}.npz'
        if dest.exists():
            with np.load(dest, allow_pickle=False) as old:
                if not np.array_equal(old['y'], out):
                    raise FileExistsError('Refusing to overwrite an unrelated reference.')
            continue
        save_month('de', dt.datetime(2019, m, 1), out, URL, folder)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', nargs='?', type=Path)
    args = parser.parse_args()
    if args.csv:
        install(args.csv)
    else:
        DATA.mkdir(exist_ok=True)
        if shutil.disk_usage(DATA).free < 2_500_000_000:
            raise OSError('Low disk space.')
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)/'SYNC01.csv'
            subprocess.run(['curl', '-fsSL', '--proto', '=https', '--max-time', '300',
                            '--max-filesize', '230000000', '-o', str(p), URL], check=True)
            install(p)
