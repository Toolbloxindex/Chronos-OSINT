"""Fetch only the 250 s, 8 kHz microphone excerpts needed for evaluation."""
import argparse
import io
from pathlib import Path
import shutil
import subprocess
import wave

from concurrent.futures import ThreadPoolExecutor
import numpy as np

from fetch_whu import REMOTE

COUNT = 8000*250


def grab(item):
    key, label, base = item
    path = base/key/f'{label}.npy'
    if path.exists():
        return
    if shutil.disk_usage(base).free < 2_500_000_000:
        raise OSError('Low disk space.')
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f'{REMOTE}/{key}/{label}.wav'
    b = subprocess.check_output(['curl','-fsSL','--proto','=https','--max-time','90',
                                 '--retry','2','--range',f'0-{COUNT*2+255}',
                                 '--max-filesize','25000000',url],timeout=300)
    with wave.open(io.BytesIO(b),'rb') as f:
        if (f.getframerate(), f.getsampwidth(), f.getnchannels()) != (8000, 2, 1):
            raise ValueError(f'Unexpected PCM in {label}.')
        n = min(COUNT, f.getnframes())
        a = np.frombuffer(f.readframes(n),dtype='<i2')
        if a.size != n or n < 8000*60:
            raise ValueError(f'Incomplete PCM in {label}.')
    with path.with_suffix('.tmp').open('wb') as f:
        np.save(f, a, allow_pickle=False)
    path.with_suffix('.tmp').replace(path)
    print(key,label,n,flush=True)


def build(base, subset):
    base.mkdir(exist_ok=True, parents=True)
    jobs = []
    if subset != 'test':
        jobs += [('H1',f'{i:03}',base) for i in range(1,43)]
    if subset != 'dev':
        jobs += [('H1',f'{i:03}',base) for i in range(43,131)]
        jobs += [('H0',f'O{i:02}',base) for i in range(1,11)]
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(grab,jobs))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('subset', choices=['dev','test','all'])
    parser.add_argument('--dest', type=Path, default=Path('research/whu8'))
    args = parser.parse_args()
    build(args.dest,args.subset)
