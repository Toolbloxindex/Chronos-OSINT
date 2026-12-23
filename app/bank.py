"""Chronological reference blocks. All origins are seconds since the UTC epoch."""
from __future__ import annotations

from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
import calendar
import json
import os

import numpy as np
from scipy import ndimage as ndi

from archive import DAYS, DEFAULT, GRIDS, NORTH_AMERICA, locations, months, nominal, read_logger, segment
from grids import DATA, BAD, month_len
import bundle
import halves

DAY=86400
KST=9*3600
KOREA_SOURCE='https://github.com/hyekyunghan/Phase-based-ENF-extraction-method/tree/main/code/FDR'

def epoch(d):
    return calendar.timegm(d.timetuple())

def utc(seconds):
    return datetime.fromtimestamp(seconds,timezone.utc)

def parse_day(text):
    if not text:
        return None
    d=datetime.strptime(text,'%Y-%m-%d')
    return epoch(d)

def kr_cache(root=DEFAULT, old=None, folder=None):
    """Make object-free high-rate reference files from Han et al.'s logger."""
    if folder is None:
        folder=locations(root,'kr')[0]/'kr'
    folder.mkdir(exist_ok=True,parents=True)
    for day in DAYS:
        dst=folder/f'{day}.npz'
        if dst.is_file():
            continue
        if old is not None and (old/f'{day}.npz').is_file():
            with np.load(old/f'{day}.npz',allow_pickle=False) as data:
                t,y=data['t'],data['y']
        else:
            t,y=read_logger(Path(root)/f'{day}.enf_ref_day.npy')
        ts=np.arange(10*DAY)/10
        mHz=np.interp(ts,t,(y-60)*1000)
        # Work only between actual readings. Missing records beyond ordinary
        # packet jitter and occasional isolated skips break the interval.
        j=np.searchsorted(t,ts).clip(1,len(t)-1)
        valid=(ts>=t[0])&(ts<=t[-1])&(t[j]-t[j-1]<=.32)&(abs(mHz)<=500)
        mHz[~valid]=BAD
        with dst.with_suffix('.tmp').open('wb') as stream:
            np.savez_compressed(stream,y=mHz.astype(np.float32),source=KOREA_SOURCE,
                                valid=int(valid.sum()),hz=10)
        dst.with_suffix('.tmp').replace(dst)

@dataclass(frozen=True)
class Block:
    grid: str
    start: int
    end: int
    desc: tuple

    @property
    def has_detail(self):
        if self.grid not in ('nordic','ie'):
            return False
        if isinstance(self.desc[0],bundle.Volume):
            return bool(self.desc[1].get('half_seconds'))
        return self.desc[2].parent.parent.name == 'precision'

    def detail(self, days=None):
        """Only touch the days that contain a short-list comparison."""
        if not self.has_detail:
            return {}
        n = self.end-self.start
        if days is None:
            days = range(n//DAY)
        if isinstance(self.desc[0],bundle.Volume):
            book,row = self.desc
            return {k:book.half_day(row,k) for k in days}
        with np.load(self.desc[2],allow_pickle=False) as data:
            code = data['half']
        if code.shape!=(n,) or code.dtype!=np.uint8 or code.max()>halves.MAXCODE:
            raise ValueError('Invalid subsecond measurements.')
        return {k:code[k*DAY:(k+1)*DAY] for k in days}

    def load(self):
        if isinstance(self.desc[0], bundle.Volume):
            return self.desc[0].load(self.desc[1])
        if self.grid=='kr':
            with np.load(self.desc[0],allow_pickle=False) as data:
                return data['y']
        d,legacy,month,days=self.desc
        # For a full legacy month return a read-only map view.
        if not days and not month.exists() and legacy is not None:
            start,end,x=legacy
            offset=int((d-start).total_seconds())
            n=self.end-self.start
            if offset>=0 and d+timedelta(seconds=n)<=end:
                return x[offset:offset+n]
        return segment(d,legacy,month,days)

def blocks(grid,root=DEFAULT,begin=None,end=None):
    if grid not in GRIDS:
        raise ValueError('Unknown grid.')
    if (path := bundle.volume(root)) is not None:
        book = bundle.open_volume(path)
        for row in book.rows[grid]:
            t, until = row['start'], row['end']
            if (begin is None or until > begin) and (end is None or t < end):
                yield Block(grid,t,until,(book,row))
        return
    if grid=='kr':
        base=locations(root,grid)[0]
        for day in DAYS:
            path=base/'kr'/f'{day}.npz'
            if not path.is_file():continue
            t=epoch(datetime.strptime(day,'%Y%m%d'))-KST
            if (begin is None or t+DAY>begin) and (end is None or t<end):
                yield Block(grid,t,t+DAY,(path,))
        return
    for desc in months(grid,root):
        d=desc[0]
        t=epoch(d)
        until=t+month_len(d.year,d.month)
        if (begin is None or until>begin) and (end is None or t<end):
            yield Block(grid,t,until,desc)

def bounded_map(fn,items,workers=3,backlog=1):
    """Bound both scheduled tasks and in-flight reference arrays."""
    if workers<2:
        yield from map(fn,items)
        return
    src=iter(items)
    pool=ThreadPoolExecutor(max_workers=workers,thread_name_prefix='chronos')
    tasks=deque()
    try:
        for i in range(workers+backlog):
            item=next(src,None)
            if item is None:break
            tasks.append(pool.submit(fn,item))
        while tasks:
            yield tasks.popleft().result()
            item=next(src,None)
            if item is not None:tasks.append(pool.submit(fn,item))
    finally:
        pool.shutdown(wait=True,cancel_futures=True)

def intervals(items,margin_seconds,begin=None,end=None,workers=2):
    """Supply the tail of the preceding month for continuous boundary matches.

    Separate study days, missing months and search boundaries are never joined.
    Each result includes the sample index where the new block starts.
    """
    def read(b):
        # Leave space for the overlap while expanding the compressed data.
        # A scan can then pass through years without copying each month.
        if (isinstance(b,Block) and isinstance(b.desc[0],bundle.Volume)
                and b.desc[1]['codec']=='d4' and 0<margin_seconds<=4096):
            buf=np.empty(margin_seconds+b.end-b.start,dtype=np.int16)
            return b,b.desc[0].load(b.desc[1],out=buf[margin_seconds:]),buf
        return b,b.load(),None

    last,tail=None,None
    for block,values,buf in bounded_map(read,items,workers):
        hz=10 if block.grid=='kr' else 1
        if len(values)!=(block.end-block.start)*hz:
            raise ValueError('The reference file has an unexpected length.')
        left=block.start if begin is None else max(block.start,begin)
        right=block.end if end is None else min(block.end,end)
        x=values[(left-block.start)*hz:(right-block.start)*hz]
        if len(x)==0:
            continue
        n=0
        if last==left and tail is not None:
            n=len(tail)
            if buf is not None and left==block.start and n<=margin_seconds:
                x=buf[margin_seconds-n:margin_seconds+len(x)]
                x[:n]=tail
            else:
                x=np.concatenate((tail,x))
        tail=x[-margin_seconds*hz:].copy() if margin_seconds>0 else None
        last=right
        yield left-n/hz,x,n,hz


def four_second_runs(y, minimum=24):
    """Find sustained 4 s cadence without guessing values between readings.

    Every accepted 4 s group contains exactly one real measurement. The
    phase has to stay fixed throughout a run. Skips, off-phase records or
    resumption of full-rate sampling end the run. The cheap initial probe
    cannot miss a run of at least 24 groups.
    """
    a = y[:len(y)//4*4].reshape(-1, 4)
    if len(a) < minimum:
        return
    probe = a[::min(16, minimum)]
    if not np.any(((probe >= -500) & (probe <= 500)).sum(1) == 1):
        return
    good = (a >= -500) & (a <= 500)
    only = good.sum(1) == 1
    if only.sum() < minimum:
        return
    for phase in range(4):
        live = only & good[:, phase]
        if live.sum() < minimum:
            continue
        edge = np.flatnonzero(np.diff(np.r_[False, live, False]))
        for i, j in edge.reshape(-1, 2):
            if j-i >= minimum:
                yield int(i*4+phase), a[i:j, phase]

def inspect_block(b):
    y=b.load()
    rate=10 if b.grid=='kr' else 1
    flags=(y>=-500)&(y<=500)
    counts=flags.reshape(-1,DAY*rate).sum(1)/rate
    if not flags.any():
        return None
    first=b.start+float(flags.argmax())/rate
    last=b.end-float(flags[::-1].argmax()+1)/rate
    sparse = sum(len(v) for _,v in four_second_runs(y)) if b.grid=='de' else 0
    row = dict(block=utc(b.start).date().isoformat(),first=utc(first).isoformat(),
               last=utc(last).isoformat(),valid=int(flags.sum()/rate),
               days=np.round(counts).astype(int).tolist())
    if sparse:
        row['four_second_samples'] = sparse
    if isinstance(b,Block) and b.has_detail:
        if isinstance(b.desc[0],bundle.Volume):
            row['half_seconds'] = b.desc[1]['half_seconds']
        else:
            row['half_seconds'] = sum(int(np.count_nonzero(a)) for a in b.detail().values())
    return row

def catalog(root=DEFAULT,workers=3):
    result={}
    for key,label in GRIDS.items():
        rows=list(filter(None,bounded_map(inspect_block,blocks(key,root),workers)))
        if not rows:continue
        if key == 'mx' or key in NORTH_AMERICA:
            for block in rows:
                block['clock_estimated'] = True
        if key == 'de' and (extras := bundle.corrections(root)):
            for block in rows:
                date = utc(parse_day(block['block']))
                a = epoch(date)
                b = a+month_len(date.year, date.month)
                if any(c['start'] < b and c['end'] > a for c in extras):
                    block['clock_estimated'] = True
        n=sum(row['valid'] for row in rows)
        result[key]=dict(name=label,hz=nominal(key),first=rows[0]['first'],
                         last=rows[-1]['last'],valid=n,blocks=rows,
                         days=sum(sum(c>0 for c in row['days']) for row in rows))
    return result

def store_catalog(root=DEFAULT):
    out=catalog(root)
    base=locations(root,'kr')[0]
    dest=base/'coverage.json'
    dest.with_suffix('.tmp').write_text(json.dumps(out,separators=(',',':')))
    dest.with_suffix('.tmp').replace(dest)
    for k,v in out.items():
        print(k,v['first'],v['last'],f"{v['valid']:,}",'seconds',v['days'],'days')

if __name__=='__main__':
    import sys
    if '--kr' in sys.argv:kr_cache()
    store_catalog()
