"""Distant meter control. Evaluate simulated sensors on a different station.

Download the original DTU 2019 archive separately (see SOURCES.md).
For private noncommercial analysis only. Neither the file nor its sample
values are included in output. The search uses only a synthesised signal
and relative sample times. These trials are separate from phone results.
"""
from pathlib import Path
from dataclasses import replace
from unittest.mock import patch
from zipfile import ZipFile
from time import monotonic
import argparse
import calendar
import hashlib
import io
import json

import numpy as np

from archive import EUROPE
from bank import bounded_map
from capture import FS
import camera
import accelerator
import instrument
import interarea
import retrieve
import verdict

ORIGIN = 1546300800
NAME = 'freq_DK2_2019.csv'
MD5 = 'f777118603304f70d46cc07f1ed7c1e1'
SECONDS = 70


def segments(source, split, count, seed):
    """Sample measured windows once, independently of reference availability."""
    with source.open('rb') as f:
        if hashlib.file_digest(f,'md5').hexdigest()!=MD5:
            raise ValueError('Expected the original DTU 2019 ZIP archive.')
    rng = np.random.default_rng(seed)
    requests=[]
    day=0
    for month in range(1,13):
        length=calendar.monthrange(2019,month)[1]
        first=8 if month==1 else 0  # separate from the exploratory week
        order=rng.permutation(np.arange(first,length))
        for index,d in enumerate(order):
            for sub in range(4):
                t=(day+int(d))*86400+int(rng.integers(180,86040))
                if (split=='development')==(month<=6):
                    requests.append((t*2,month,index,sub))
        day+=length
    requests.sort()
    saved={}
    with ZipFile(source) as book, book.open(NAME) as f:
        if f.readline().strip()!=b'timestamp,freq':
            raise ValueError('Unexpected DTU file.')
        pos=0
        pending=0
        tail=[]
        while buf:=f.read(4*1024**2):
            if buf[-1:]!=b'\n':
                buf+=f.readline(256)
            rows=tail+buf.splitlines()
            end=pos+len(rows)
            take=2*SECONDS
            while pending<len(requests) and requests[pending][0]+take<=end:
                tick,m,i,j=requests[pending]
                pending+=1
                if tick<pos or (m,i) in saved:
                    continue
                clip=rows[tick-pos:tick-pos+take]
                if not all(b',' in row and not row.startswith(b',') and not row.endswith(b',') for row in clip):
                    continue
                z=np.loadtxt(clip,delimiter=',')
                if z.shape!=(take,2) or not np.isfinite(z).all():
                    continue
                times,freq=z[:,0]*.001,(z[:,1]-50.)*1000
                delta=np.diff(times)
                if (delta.min()<.49 or delta.max()>.51 or abs(freq).max()>250
                        or abs(times[0]-ORIGIN-.5*tick)>1.):
                    continue
                # Preserve the measured fractional sampling lattice.
                saved[m,i]=(times-times[0]-2.,freq,float(times[0]+2.))
            tail=rows[-take:]
            pos=end-len(tail)
        if pos+len(tail)!=2*365*86400:
            raise ValueError('Unexpected number of DTU rows.')
    out=[]
    for month in (range(1,7) if split=='development' else range(7,13)):
        rows=[v for (k,i),v in sorted(saved.items()) if k==month]
        if len(rows)<count:
            raise ValueError(f'Only {len(rows)} complete days sampled in month {month}.')
        out.extend(rows[:count])
    return out


def render(job):
    i,n,seq,seed=job
    u,v=seq
    rng=np.random.default_rng(seed+10000*n+i)
    t=np.arange(n*FS)/FS
    f=np.interp(t+rng.uniform(-.45,.45),u,v)
    h=int(rng.choice([2,4,8]))
    phase=2*np.pi*(t*50.+np.cumsum(f+rng.normal(0,1.3))/(1000*FS))
    carrier=.28*np.sin(h*phase+rng.uniform(-np.pi,np.pi))+.0015*rng.standard_normal(len(t))
    fps=30 if i%2 else 60
    profile=('steady','drift','pan')[i%3]
    a,pts,_=camera.camera(np.empty(n),rng,fps,profile,axis=int(i%7==6),measured=(u,v))
    signals,_=instrument.measure(carrier.astype('f'),(a,pts))
    qs,_=verdict.queries({k:t for k,t in signals.items() if t.quality>=.23})
    return qs


def score(decision,target):
    m=decision['best']
    ok=bool(decision['accepted'])
    delta=float(m['start']-target) if m and m['grid']=='nordic' else None
    good=delta is not None and abs(delta)<=5.
    return dict(passed=ok,within5=good,wrong=ok and not good,
                delta_s=round(delta,3) if good else None,
                distant=bool(m and 'area_support' in m['stats']))


def decide(banks):
    return {k:verdict.evaluate(banks,None if k=='auto' else {k}) for k in ('audio','video','auto')}


def local(banks):
    with patch.object(interarea,'compare',return_value=None):
        return decide(banks)


def evaluate(gallery,records,sequences,n):
    results=[]
    for i,qs in enumerate(records):
        tabs={g:{k:t[i,k] for k in qs} for g,t in gallery.items()}
        plain={g:{k:replace(v,detail=None) for k,v in rows.items()} for g,rows in tabs.items()}
        reports={'whole':local(plain),'half':local(tabs),'full':decide(tabs)}
        # Only the scoring and omission steps can see the target.
        target=sequences[i][2]
        masked={g:{k:t.filter(lambda starts: abs(starts-target)>86400.) if g=='nordic' else t
                   for k,t in rows.items()} for g,rows in tabs.items()}
        reports['masked']=decide(masked)
        entry=dict(index=i,seconds=n,profile=('steady','drift','pan')[i%3])
        for method,r in reports.items():
            entry[method]={k:score(item,target) for k,item in r.items()}
        results.append(entry)
    return results


def run(output,source,root,split,lengths,seed,count,scope):
    start=monotonic()
    samples=segments(source,split,count,seed)
    print(split,len(samples),'recording windows',round(monotonic()-start,1),flush=True)
    records=[]
    for n in lengths:
        if not 10<=n<=60:
            raise ValueError('Expected clips from ten to sixty seconds.')
        jobs=((i,n,(u,v),seed) for i,(u,v,_) in enumerate(samples))
        qs=list(bounded_map(render,jobs,2))
        inputs={(i,key):v for i,items in enumerate(qs) for key,v in items.items()}
        gallery={}
        for g in EUROPE if scope=='eu' else [scope]:
            gallery[g]=retrieve.search_grid(inputs,g,root,workers=3)
            accelerator.clear()
        part=evaluate(gallery,qs,samples,n)
        records.extend(part)
        temp=output.with_suffix('.tmp')
        temp.write_text(json.dumps(records,separators=(',',':'),allow_nan=False))
        temp.replace(output)
        print(n,len(part),round(monotonic()-start,1),flush=True)
        for k in ('audio','video','auto'):
            for mode in ('whole','half','full','masked'):
                a=[r[mode][k]for r in part]
                print(k,mode,'top',sum(r['within5']for r in a),'reports',sum(r['passed']for r in a),
                      'wrong',sum(r['wrong']for r in a),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--split',choices=['development','test'],default='development')
    p.add_argument('--scope',choices=['nordic','eu'],default='nordic')
    p.add_argument('--seed',type=int,default=949183)
    p.add_argument('--count',type=int,default=10,help='Windows per month, over six months.')
    p.add_argument('--lengths',type=int,nargs='+',default=[20,24,30,45,60])
    run(**vars(p.parse_args()))
