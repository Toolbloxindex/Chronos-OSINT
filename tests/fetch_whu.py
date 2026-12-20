"""Build a compact evaluation cache from the public ENF-WHU release.

Run with a destination directory. Downloads only this research dataset.
Keeps the first 250 s of the microphone at 2.4 kHz and 10 Hz voltage
phasors (complex fundamental). No remote code or object arrays are loaded.
"""
from pathlib import Path
import argparse
import io, json, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.io import wavfile
from scipy import signal

REV = '78ed7f3784949f769f291fc1cb94acd10da6322f'
REMOTE = f'https://raw.githubusercontent.com/ghua-ac/ENF-WHU-Dataset/{REV}/ENF-WHU-Dataset'
GROUPS = ('001 002 003-004 005 006-007 008-009 010 011 012-013 014 015 '
          '016-019 020-025 026-028 029 030-033 034-037 038 039-042 043-059 '
          '060-064 065-069 070 071-079 080-088 089-107 108-115 116-130').split()

def prepare(root, path):
    key, name = path.split('/')
    out = root / key / (name[:-4]+'.npy')
    if out.exists(): return
    out.parent.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(root).free < 2_250_000_000: raise RuntimeError('Low disk space')
    buf = subprocess.check_output(['curl','-fsSL','--proto','=https','--max-time','180',
                    '--retry','2','--max-filesize','75000000',f'{REMOTE}/{path}'],timeout=600)
    fs, x = wavfile.read(io.BytesIO(buf))
    if x.ndim!=1 or x.dtype!=np.int16:
        raise ValueError(f'Unexpected shape or type for {path}')
    if 'ref' in key:
        if fs != 400: raise ValueError('Expected 400 Hz references')
        blocks=x[:len(x)//40*40].reshape(-1,40)
        z=blocks @ np.exp(-2j*np.pi*np.arange(40)*50/fs).astype(np.complex64)
        y=z.astype('complex64')
    else:
        if fs != 8000: raise ValueError('Expected 8 kHz microphones')
        y=signal.resample_poly(x[:250*fs].astype(np.float32)/32768,3,10)
    with out.with_suffix('.tmp').open('wb') as f: np.save(f,y,allow_pickle=False)
    out.with_suffix('.tmp').replace(out)
    print(path, len(y), flush=True)

def build(root, groups, voltage_only=False):
    todo=[]
    for group in groups:
        numbers=list(map(int,group.split('-')))
        for i in range(numbers[0],numbers[-1]+1):
            todo.append(f'H1_ref/{i:03}_ref.wav')
            if not voltage_only:
                todo.append(f'H1/{i:03}.wav')
        todo.append(f'H1_ref_one_day/{group}_ref.wav')
    if not voltage_only:
        todo.extend([f'H0/O{i:02}.wav' for i in range(1,11)])
    def attempt(item):
        try: prepare(root,item)
        except Exception as e:
            print('ERROR',item,str(e)[:250],flush=True)
            raise
    with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(attempt,todo))

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dest', type=Path)
    parser.add_argument('--voltage-only', action='store_true',
                        help='Use whu_wide.py for original-rate microphone samples.')
    args = parser.parse_args()
    build(args.dest, GROUPS, args.voltage_only)
