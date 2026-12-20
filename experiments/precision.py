"""Assemble measured half-second refinements in UTC.

Build the observation caches first with finland_fine.py and dublin.py --fine.
The published coarse measurements remain available under data/<grid>. A
reversible monthly overlay in data/precision/ takes precedence when present.
"""
from pathlib import Path
from datetime import datetime, timedelta
from functools import lru_cache
import argparse
import hashlib
import json
import shutil
import numpy as np

from grids import DATA, BAD, month_len
from import_eu import epoch, utc_seconds
from dublin import locked, SOURCE, CACHE as DUBLIN
from finland_fine import CACHE as FINLAND
import halves


def check(year,month,y,half):
    n = month_len(year,month)
    if y.shape!=(n,) or y.dtype!=np.int16 or half.shape!=y.shape or half.dtype!=np.uint8:
        raise ValueError('Expected exactly one UTC month.')
    if np.any((half!=0)&(y==BAD)) or half.max()>halves.MAXCODE:
        raise ValueError('Invalid half-second data.')
    if np.any((y!=BAD)&((y < -500)|(y > 500))):
        raise ValueError('Invalid frequency.')


def save(grid,key,y,half,diagnostic,folder):
    y = np.ascontiguousarray(y)
    half = np.ascontiguousarray(half)
    check(*map(int,key.split('-')),y,half)
    target=folder/'precision'/grid/f'{key}.npz'
    target.parent.mkdir(parents=True,exist_ok=True)
    stats=dict(month=key,grid=grid,valid=int(np.sum(y!=BAD)),fine=int(np.count_nonzero(half)),
               sha256=hashlib.sha256(y).hexdigest(),detail_sha256=hashlib.sha256(half).hexdigest(),
               **diagnostic)
    if shutil.disk_usage(target.parent).free<2_500_000_000:
        raise OSError('Not enough space to stage subsecond data.')
    name=target.with_suffix('.tmp')
    with name.open('wb') as f:
        np.savez_compressed(f,y=y,half=half,audit=json.dumps(stats))
    with np.load(name,allow_pickle=False) as test:
        if not np.array_equal(test['y'],y) or not np.array_equal(test['half'],half):
            raise ValueError('Round trip failed.')
    name.replace(target)
    return stats


def ireland(year,folder):
    with np.load(DUBLIN/'fine'/f'{year}.npz',allow_pickle=False) as data:
        stats=json.loads(str(data['summary']))
        if stats['year']!=year or stats['sha256']!=SOURCE[year][2]:
            raise ValueError('Incorrect Irish year or checksum.')
        y,half=data['y'],data['half']
        unlocked=~locked(data['gps'])
        y.reshape(-1,60)[unlocked]=BAD
        half.reshape(-1,60)[unlocked]=0
    pos=0
    for m in range(1,13):
        key=f'{year}-{m:02}'
        span=slice(pos,pos+month_len(year,m))
        pos=span.stop
        if np.sum(y[span]!=BAD)<3600:
            continue
        with np.load(DATA/'ie'/f'{key}.npz',allow_pickle=False) as old:
            if not np.array_equal(y[span],old['y']):
                raise ValueError('Disagreement with the one-second Irish archive.')
        info=dict(source_sha256=stats['sha256'],coarse_unchanged=True)
        yield save('ie',key,y[span],half[span],info,folder)


@lru_cache(maxsize=2)
def local(key):
    path=FINLAND/(key+'.npz')
    with np.load(path,allow_pickle=False) as r:
        y,half,first=r['y'],r['half'],r['first']
        stats=json.loads(str(r['audit']))
    if stats['month']!=key:
        raise ValueError('Wrong Nordic source month.')
    date=datetime.strptime(key,'%Y-%m')
    check(date.year,date.month,y,half)
    hours=np.arange(len(y)//3600)*3600+epoch(date)
    utc=utc_seconds(hours,date.year,'nordic')
    return utc,(y.reshape(-1,3600),half.reshape(-1,3600),first.reshape(-1,3600)),stats


def nordic(key,folder):
    date=datetime.strptime(key,'%Y-%m')
    n=month_len(date.year,date.month)
    until=date+timedelta(seconds=n)
    start=epoch(date)
    old=np.full(n,BAD,'i2')
    previous=DATA/'nordic'/f'{key}.npz'
    if previous.is_file():
        with np.load(previous,allow_pickle=False) as z:
            old[:]=z['y']
    new=np.full(n,BAD,'i2')
    first=np.full(n,BAD,'i2')
    half=np.zeros(n,'u1')
    occupied=np.zeros(n//3600,bool)
    sources={}
    for k in (key,until.strftime('%Y-%m')):
        if k<'2015-01' or k>'2026-09':
            continue
        stamps,cols,metadata=local(k)
        hours=(stamps-start)//3600
        # The clock helper returns epoch zero for ambiguous and missing
        # hours. Neither occurrence of a folded autumn hour is guessed.
        valid=(stamps!=0)&(hours>=0)&(hours<n//3600)
        index=hours[valid]
        if len(np.unique(index))!=len(index) or occupied[index].any():
            raise ValueError('Overlapping UTC hours.')
        occupied[index]=True
        for array,raw in zip((new,half,first),cols):
            array.reshape(-1,3600)[index]=raw[valid]
        sources[k]=metadata['sha256']
    # Preserve isolated, previously measured whole-second values that
    # do not have enough ticks for an average. They receive no fine code.
    overlap=(first!=BAD)&(old!=BAD)
    d=first[overlap].astype('i4')-old[overlap]
    y=np.where(new==BAD,old,new)
    info=dict(sources=sources,overlap=int(overlap.sum()),new_means=int(np.sum(new!=BAD)),
              added=int(np.sum((new!=BAD)&(old==BAD))),
              coarse_only=int(np.sum((new==BAD)&(old!=BAD))),
              within_one_mhz=round(float(np.mean(abs(d)<=1)),7) if len(d) else None,
              rms_mhz=round(float(np.mean(d.astype('d')**2)**.5),6) if len(d) else None)
    if len(d)>10000 and np.mean(abs(d)<=10)<.90:
        raise ValueError(f'Investigate clocks for {key} {info}')
    return save('nordic',key,y,half,info,folder)


def months():
    t=datetime(2014,12,1)
    while t<datetime(2026,10,1):
        yield t.strftime('%Y-%m')
        t+=timedelta(seconds=month_len(t.year,t.month))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('region',choices=['ie','nordic'])
    p.add_argument('parts',nargs='*')
    p.add_argument('--folder',type=Path,default=DATA)
    args=p.parse_args()
    if args.region=='nordic':
        for k in args.parts or months():
            print(json.dumps(nordic(k,args.folder)),flush=True)
    else:
        for year in args.parts or SOURCE:
            for stats in ireland(int(year),args.folder):
                print(json.dumps(stats),flush=True)
