"""UCD Frequency Disturbance Recorder archive, Ireland 2014–2017.

Stream the public ZIPs without saving raw measurements. Verify all compressed
members and the published SHA-256 for each complete year before installation.
The year summary contains only measured millihertz, satellite counts and QA.
See SOURCES.md for attribution and clock documentation.
"""
from pathlib import Path
from datetime import datetime
import argparse
import calendar
import ctypes
import hashlib
import json
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import zlib

import numpy as np
from grids import DATA, BAD, save_month, month_len
import halves

BASE = Path(__file__).resolve().parents[1]
CACHE = BASE/'research'/'ireland'
SOURCE = {
    2014: ('y9nrh', 1319573247, 'd0f2b073d4464e2bef8a192c43db959cf7d5d4df29c3389693425b37484a321f'),
    2015: ('38fnx', 2757015411, 'ee8cfa31afaaf0af9c86179a309d222cac0f824261f7a2111e46f4d5c4cc5708'),
    2016: ('8dqk2', 1924216435, '7e9c3e9af5b81a5970e7920fe6c37b0605f28b4a05b6ddddcff9053ea84a733c'),
    2017: ('5rsq9', 2529850336, '18d5e0e0ac09785ddbcb177b7cf2ea23d766e720a955e255ecb2f356db791655')
}
DAY = 86400
CONFLICT = -32767


def download(tag, size):
    """Single sequential HTTPS stream. Resume only an interrupted transfer."""
    url = f'https://osf.io/{tag}/download'
    position = 0
    for attempt in range(5):
        cmd = ['curl','-fsSL','--proto','=https','--speed-limit','4096','--speed-time','180',
               '--max-time','7200','--max-filesize',str(size-position)]
        if position:
            cmd += ['--range', str(position)+'-']
        with subprocess.Popen([*cmd,url], stdout=subprocess.PIPE) as p:
            try:
                while block := p.stdout.read(1024**2):
                    position += len(block)
                    if position > size:
                        raise ValueError('Unexpected archive size.')
                    yield block
            finally:
                if position != size and p.poll() is None and sys.exc_info()[0]:
                    p.terminate()
            status = p.wait()
        if position == size and status == 0:
            return
        if status not in (18, 28, 55, 56, 92) or position >= size or attempt==4:
            raise OSError(f'Archive transfer incomplete at byte {position}.')
        print('Interrupted transfer, resuming after cooldown.',flush=True)
        time.sleep(120)
    raise OSError('Incomplete archive.')


class Sequence:
    def __init__(self, blocks):
        self.blocks = iter(blocks)
        self.sha = hashlib.sha256()
        self.pending = b''
        self.bytes = 0

    def read(self, n):
        out = []
        while n:
            if not self.pending:
                self.pending = next(self.blocks, None)
                if self.pending is None:
                    raise ValueError('Truncated reference archive.')
                self.sha.update(self.pending)
                self.bytes += len(self.pending)
            k = min(n,len(self.pending))
            out.append(self.pending[:k])
            self.pending = self.pending[k:]
            n -= k
        return b''.join(out)

    def verify(self, size, digest):
        for chunk in self.blocks:
            self.sha.update(chunk)
            self.bytes += len(chunk)
        if self.bytes != size or self.sha.hexdigest() != digest:
            raise ValueError('Archive identity check failed.')


def members(s):
    while True:
        marker = s.read(4)
        if marker == b'PK\x01\x02':
            return
        if marker != b'PK\x03\x04':
            raise ValueError('Invalid ZIP entry.')
        _,flags,method,_,_,crc,m,n,ln,extra = struct.unpack('<5H3I2H',s.read(26))
        name = s.read(ln)
        s.read(extra)
        if flags or m>14_000_000 or n>60_000_000 or method not in (0,8):
            raise ValueError('Unexpected member type or size.')
        if method == 8:
            decoder = zlib.decompressobj(-15)
            raw = decoder.decompress(s.read(m), max_length=n+1)
            if not decoder.eof or decoder.unused_data:
                raise ValueError('Invalid compressed entry.')
        else:
            raw = s.read(m)
        if len(raw) != n or zlib.crc32(raw) != crc:
            raise ValueError('Failed member integrity check.')
        # Only the measurement rows can provide calendar times.
        if n and name.lower().endswith(b'.txt'):
            yield raw


def reader(folder):
    compiler = shutil.which('clang++') or shutil.which('g++')
    if not compiler:
        raise OSError('A C++17 compiler is required for importing the Irish data.')
    target = Path(folder)/'reader.so'
    subprocess.run([compiler,'-std=c++17','-O3','-fPIC','-shared',
                    str(BASE/'native'/'fdr.cpp'),'-o',str(target)],check=True,timeout=60)
    method = ctypes.CDLL(str(target)).parse_fdr
    def ptr(t):
        return np.ctypeslib.ndpointer(dtype=t,ndim=1,flags=('C_CONTIGUOUS','ALIGNED'))
    method.argtypes = [ctypes.c_char_p,ctypes.c_int,ctypes.c_int,
                       ptr(np.int32), ptr(np.int32), ptr(np.int16), ptr(np.int8), ptr(np.int32)]
    method.restype = ctypes.c_int
    return method


def unpack(body, method):
    count = body.count(b'\n')+1
    dest = [np.empty(count,t) for t in (np.int32,np.int32,np.int16,np.int8,np.int32)]
    n = method(body,len(body),count,*dest)
    if n<0:
        raise ValueError('Invalid FDR record count.')
    return [v[:n] for v in dest]


def accumulate(raw, method, base, y, gps, stats, detail=None):
    dates, idx, mhz, satellites, units = unpack(raw,method)
    stats['lines'] += raw.count(b'\n')
    stats['parsed'] += len(idx)
    if not len(idx):
        return
    for unit in np.unique(units):
        tag = str(unit)
        stats['units'][tag] = stats['units'].get(tag,0)+int(np.count_nonzero(units==unit))
    # Never assume that filenames are correct, rows sorted, or conversion
    # numbers unique. Abstain on conflicting repeated observations.
    borders = np.r_[0,np.flatnonzero(np.diff(dates))+1,len(dates)]
    for i,j in zip(borders[:-1],borders[1:]):
        if j-i<8:
            continue
        try:
            day = datetime.strptime(f'{dates[i]:06d}', '%m%d%y')
        except ValueError:
            stats['bad_date'] += int(j-i)
            continue
        if day.year != base.year:
            stats['bad_date'] += int(j-i)
            continue
        a = (day-base).days*DAY
        use = idx[i:j]
        t = satellites[i:j]
        sat = t>=0
        minutes = a//60+use[sat]//600
        # If a status sample repeats, require the lower of the counts.
        np.minimum.at(gps, minutes, t[sat])
        tile = np.full((DAY,10),BAD,dtype=np.int16)
        tile.flat[use] = mhz[i:j]
        if not np.all(np.diff(use)>0):
            conflict = tile.flat[use] != mhz[i:j]
            tile.flat[use[conflict]] = BAD
        low = tile.min(1)
        high = tile.max(1)
        count = np.count_nonzero(tile!=BAD, axis=1)
        low[low==BAD] = np.where(tile[low==BAD] == BAD, 32767, tile[low==BAD]).min(1)
        ok = (count>=8) & (high.astype('i4')-low <= 1800)
        total = tile.sum(1, dtype='i4')-(10-count)*int(BAD)
        fresh = np.rint(total[ok]/(count[ok]*10)).astype('i2')
        old = y[a:a+DAY][ok]
        clash = (old!=BAD) & (old!=fresh)
        stats['overlap'] += int(np.count_nonzero(old!=BAD))
        stats['conflict'] += int(clash.sum())
        if detail is not None:
            ticks = tile[ok].reshape(-1,2,5)
            valid = ticks!=BAD
            counts = valid.sum(2)
            left,right = (np.where(valid,ticks,0).sum(2)/(counts.clip(1)*10)).T
            sub = halves.encode(fresh,left,right,(counts.min(1)>=4)&~clash)
            other = detail[a:a+DAY][ok]
            sub[(old!=BAD)&(other!=sub)] = 0
            detail[a:a+DAY][ok] = sub
        fresh[clash] = CONFLICT
        y[a:a+DAY][ok] = fresh


def collect(year, target, method, fine=False):
    tag,size,digest = SOURCE[year]
    s = Sequence(download(tag,size))
    base = datetime(year,1,1)
    n = DAY*(365+calendar.isleap(year))
    y = np.full(n,BAD,'i2')
    gps = np.full(n//60,127,'i1')
    detail = np.zeros(n,'u1') if fine else None
    stats = dict(year=year, lines=0, parsed=0, units={}, bad_date=0, overlap=0, conflict=0)
    t0 = time.monotonic()
    for k,raw in enumerate(members(s)):
        accumulate(raw,method,base,y,gps,stats,detail)
        if k%20 == 0:
            print(year,k+1,round(s.bytes/size*100,1),'%',stats['parsed'],'rows',
                  round(time.monotonic()-t0,1),'s',flush=True)
    s.verify(size,digest)
    y[y==CONFLICT] = BAD
    stats['readings'] = int(np.count_nonzero(y!=BAD))
    gps[gps==127] = -1
    stats['satellite_minutes'] = {str(i):int(np.count_nonzero(gps==i)) for i in np.unique(gps)}
    stats['sha256'] = digest
    fields = {}
    if fine:
        detail[y==BAD] = 0
        stats['with_detail'] = int(np.count_nonzero(detail))
        earlier = CACHE/f'{year}.npz'
        if earlier.is_file():
            with np.load(earlier,allow_pickle=False) as z:
                if not np.array_equal(y,z['y']) or not np.array_equal(gps,z['gps']):
                    raise ValueError('One-second reconstruction changed.')
            stats['same_seconds'] = True
        fields.update(half=detail)
    if shutil.disk_usage(target.parent).free < 2_500_000_000:
        raise OSError('Not enough space to stage this year.')
    with target.with_suffix('.tmp').open('wb') as f:
        np.savez_compressed(f,y=y,gps=gps,summary=json.dumps(stats),**fields)
    target.with_suffix('.tmp').replace(target)
    print(json.dumps(stats),flush=True)


def locked(gps):
    """Conservative interpretation of the FNET FDR manual, pp. 5–6.

    Start each continuous run with a four-satellite fix. Subsequent
    counts >=1 are sufficient to keep tracking. Every missing or zero
    count breaks the run until a new full fix has been seen.
    """
    m = np.arange(len(gps))
    fix = np.maximum.accumulate(np.where(gps>=4,m,-1))
    gap = np.maximum.accumulate(np.where(gps<1,m,-1))
    return fix>gap


def install(year, path):
    with np.load(path,allow_pickle=False) as z:
        stats = json.loads(str(z['summary']))
        if stats['year']!=year or stats['sha256']!=SOURCE[year][2]:
            raise ValueError('Unexpected source year or checksum.')
        y,gps = z['y'],z['gps']
    y.reshape(-1,60)[~locked(gps)] = BAD
    if len(y) != DAY*(365+calendar.isleap(year)):
        raise ValueError('Wrong year length.')
    idx = 0
    for m in range(1,13):
        n = month_len(year,m)
        v = y[idx:idx+n]
        if np.count_nonzero(v!=BAD) >= 3600:
            save_month('ie',datetime(year,m,1),v,'UCD, https://osf.io/'+SOURCE[year][0])
        idx += n


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('years', type=int, nargs='+', choices=SOURCE)
    p.add_argument('--install', action='store_true')
    p.add_argument('--fine',action='store_true',help='Also retain measured half-second detail.')
    args = p.parse_args()
    directory = CACHE/'fine' if args.fine else CACHE
    directory.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory) as folder:
        method = reader(folder)
        for year in args.years:
            path = directory/f'{year}.npz'
            if not path.exists():
                collect(year,path,method,args.fine)
            if args.install:
                install(year,path)
