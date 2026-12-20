"""Convert Nordic 100 ms observations into clock-checked half seconds.

Operate on one public archive at a time. No ZIP paths are extracted to disk.
Retain the original first tick separately for audit against the earlier
one-second importer. Do not mix the local and UTC monthly boundaries.
"""
from pathlib import Path
import argparse
import calendar
import ctypes
from datetime import datetime, timezone
import hashlib
import json
import shutil
import subprocess
import tempfile
import time

import numpy as np
from grids import DATA, BAD, month_len
from import_eu import epoch, utc_seconds, fingrid_links
import halves

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT/'research'/'fingrid'
MAX = 310_000_000
EMPTY = -2147483647
FIELDS = ('lines','headers','dates','invalid','ticks','repeat','conflicting')


def compiler(folder):
    target = Path(folder)/'meter.dylib'
    cxx = shutil.which('clang++') or shutil.which('g++')
    if not cxx:
        raise OSError('A C++17 compiler is required to import Nordic meter readings.')
    subprocess.run([cxx,'-std=c++17','-O3','-fPIC','-shared',str(ROOT/'native/fingrid.cpp'),
                    '-o',str(target)],check=True,timeout=60)
    fun = ctypes.CDLL(str(target)).fingrid_read
    integer = ctypes.c_int
    fun.argtypes = [ctypes.c_char_p,integer,integer,integer,integer,
                    np.ctypeslib.ndpointer(np.int32,1,flags='C_CONTIGUOUS'),integer,
                    np.ctypeslib.ndpointer(np.int64,1,flags='C_CONTIGUOUS')]
    fun.restype = integer
    return fun


def read_block(file, key, read):
    y,m = map(int,key.split('-'))
    days = calendar.monthrange(y,m)[1]
    ticks = np.full(days*864000, EMPTY, 'i4')
    diag = np.zeros(len(FIELDS), 'i8')
    total = 0
    while data := file.read(4*1024**2):
        if not data.endswith(b'\n'):
            data += file.readline(512)
        total += len(data)
        if total > 1_300_000_000:
            raise OSError('Unexpected size for a Nordic month.')
        if read(data,len(data),y,m,days,ticks,ticks.size,diag):
            raise OSError('The Nordic reader failed.')
    if diag[4] < .05*ticks.size or diag[1] > .01*max(1,diag[0]):
        raise ValueError(f'Unexpected format or very little valid data for {key} {diag.tolist()}')
    return ticks.reshape(-1,10), dict(zip(FIELDS,map(int,diag)))


def reduce_ticks(block):
    """At least 8 of 10 ticks per mean and 4 of 5 per half, no filling."""
    y = np.full(len(block),BAD,'i2')
    instant = np.full_like(y,BAD)
    detail = np.zeros(len(y),'u1')
    for start in range(0,len(y),172800):
        end = min(len(y),start+172800)
        x = block[start:end]
        good = (x>=-50000)&(x<=50000)
        mark = good[:,0]
        instant[start:end][mark] = np.rint(x[mark,0]*.01).astype('i2')
        low = np.where(good,x,50000).min(1)
        high = np.where(good,x,-50000).max(1)
        n = good.reshape(-1,2,5).sum(2)
        a = np.where(good,x,0).reshape(-1,2,5).sum(2)
        complete = (n.sum(1)>=8)&(high-low<=18000)
        central = np.rint(a.sum(1)/n.sum(1).clip(1)*.01)
        y[start:end][complete] = central[complete].astype('i2')
        left,right = (.01*a/n.clip(1)).T
        detail[start:end] = halves.encode(central,left,right,complete & (n.min(1)>=4))
    return y,detail,instant


def write(target, *arrays, stats):
    tmp = target.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f,y=arrays[0],half=arrays[1],first=arrays[2],audit=json.dumps(stats))
    with np.load(tmp,allow_pickle=False) as test:
        for key,a in zip(('y','half','first'),arrays):
            if not np.array_equal(test[key],a):
                raise ValueError('Mismatch after compression.')
    tmp.replace(target)


def extract(file,key,url,target,read):
    with file.open('rb') as f:
        sha = hashlib.file_digest(f,'sha256').hexdigest()
    with subprocess.Popen(['bsdtar','-xOf',str(file)],stdout=subprocess.PIPE) as p:
        try:
            a,stats = read_block(p.stdout,key,read)
        finally:
            p.stdout.close()
        if p.wait()!=0:
            raise OSError('The archive could not be decoded.')
    cols = reduce_ticks(a)
    stats.update(month=key,url=url,sha256=sha,bytes=file.stat().st_size,
                 good=int(np.sum(cols[0]!=BAD)),detail=int(np.count_nonzero(cols[1])))
    write(target,*cols,stats=stats)
    return stats


def download(url,path):
    if not url.startswith('https://data.fingrid.fi/files/339/'):
        raise ValueError('Expected an official public Fingrid download.')
    for attempt in range(3):
        headers = path.with_suffix('.txt')
        reply = subprocess.run(['curl','-fsSL','--proto','=https','--max-time','720',
                        '--max-filesize',str(MAX),'-D',str(headers),'-o',str(path),url])
        if reply.returncode == 0:
            return
        head = headers.read_text(errors='replace').lower() if headers.exists() else ''
        if ' 404 ' in head or ' 403 ' in head:
            raise OSError('The monthly archive is not available.')
        after = next((v.split(':',1)[1].strip() for v in head.splitlines()
                      if v.startswith('retry-after:')),'')
        if attempt<2:
            time.sleep(max(600 if ' 429 ' in head else 60, int(after) if after.isdecimal() else 0))
    raise OSError('Monthly download failed.')


def build(keys, folder=CACHE, local=None, index=None, spacing=20.):
    folder.mkdir(exist_ok=True,parents=True)
    links = fingrid_links(index.read_text() if index else None)
    if not links:
        raise ValueError('No published links.')
    previous = 0.
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        read = compiler(temp)
        for key in keys or sorted(links):
            target = folder/f'{key}.npz'
            if target.is_file():
                continue
            url = links[key]
            if shutil.disk_usage(folder).free < MAX+2_600_000_000:
                raise OSError('Insufficient free space to safely read this month.')
            t = time.monotonic()
            path = local/Path(url).name if local else None
            if (not path or not path.is_file()) and local:
                path = local/(key+Path(url).suffix)
            if (not path or not path.is_file()) and key=='2026-05':
                path = ROOT/'research/may.7z'
            try:
                with tempfile.TemporaryDirectory(dir=folder) as scratch:
                    if not path or not path.is_file():
                        elapsed = t-previous
                        if elapsed<spacing:
                            time.sleep(spacing-elapsed)
                        previous = time.monotonic()
                        path = Path(scratch)/Path(url).name
                        download(url,path)
                    stats = extract(path,key,url,target,read)
                print(key,stats['good'],stats['detail'],'means and halves',
                      stats['invalid'],'invalid',stats['dates'],'other times',
                      round(time.monotonic()-t,1),'s',flush=True)
            except (OSError,ValueError,subprocess.SubprocessError) as exc:
                print('ERROR',key,str(exc)[:150],flush=True)
                if isinstance(exc,OSError) and 'download failed' in str(exc):
                    raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('keys',nargs='*')
    p.add_argument('--folder',type=Path,default=CACHE)
    p.add_argument('--local',type=Path)
    p.add_argument('--index',type=Path)
    build(**vars(p.parse_args()))
