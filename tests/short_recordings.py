"""Short, relatively clear electrical tones, with the original signal timing.

Independent phase offset, drift, amplitude, electrical order and noise.
These synthetic signals come from the reference measurements themselves.
They test duration, time alignment and ambiguity, not phone success rates.
Each query is tested across Europe, in its own grid, after excluding its
day and in three separate wrong grids. Uses measured half seconds when
available. No injected reference or label data reach the matcher.
"""
from pathlib import Path
import argparse
import json
from time import monotonic

import numpy as np
from scipy import signal

from bank import blocks, bounded_map, DAY, parse_day
from capture import FS
import halves
import harmonic_pairs
from instrument import EUROPE
from interference import measure
import verdict


def segment(root,g,rng,n):
    choices = list(blocks(g,root,parse_day('2014-01-01'),parse_day('2025-01-01')))
    if not choices:
        raise ValueError(f'No reference data for {g}.')
    for _ in range(500):
        block = choices[rng.integers(len(choices))]
        raw = block.load()
        j = rng.integers(30,len(raw)-n-30)
        t = block.start+int(j)
        y = raw[j:j+n].astype(float)
        if abs(y).max()>165 or y.std()<1:
            continue
        if block.has_detail:
            day,r = divmod(int(j),DAY)
            if r+n>DAY:
                continue
            detail = block.detail([day]).get(day)
            if detail is None or not np.all(detail[r:r+n]):
                continue
            return halves.decode(y,detail[r:r+n]),t,2
        return y,t,1
    raise RuntimeError('No fully measured interval.')


def synthesize(y,rate,rng,shape):
    n = len(y)//rate
    t = np.arange(n*FS)/FS
    bias = rng.normal(0.,2.8)
    shift = rng.uniform(-.45,.45)
    u = (t+shift)*rate-.5
    h = int(rng.choice([1,2,4,6,8]))
    snr = rng.uniform(0.,40.)
    if shape==1:
        u += np.sin(2*np.pi*u)/9.
    f = np.interp(u,np.arange(len(y)),y)
    if shape in (2,3):
        # A local disturbance is absent from the source reference.
        knots = np.arange(0,n+1,.2)
        f += np.interp(t,knots,rng.normal(size=len(knots))*(.25 if shape==2 else 1.))
    phase = 2*np.pi*h*(t*50.+np.cumsum(f+bias)/(1000*FS))
    env = np.interp(t,np.arange(n+1),rng.uniform(.65,1.12,n+1))
    v = rng.standard_normal(len(t))
    if shape in (1,3):
        v = signal.lfilter([1.],[1.,-.92],v)
        v /= v.std()
    x = env*np.sin(phase+rng.uniform(-np.pi,np.pi))+v*10**(-snr/20)
    return (.8*x/abs(x).max()).astype('f'),dict(order=h,snr=snr,bias=bias,shift=shift)


def sample(job):
    i,n,seed,root = job
    g,shape = EUROPE[i%4],(i//4)%4
    rng = np.random.default_rng([n,i,seed])
    y,t,rate = segment(root,g,rng,n)
    x,meta = synthesize(y,rate,rng,shape)
    q = measure(x)
    return ({'audio':q} if q else {}),dict(source=g,target=int(t),seconds=n,index=i,
            shape=shape,rate=rate,diagnostic=q.summary() if q else None,**meta)


def report(tables,label):
    result = verdict.evaluate(tables)
    row = harmonic_pairs.score(result,label)
    m = result['best']
    if m:
        row.update(grid=m['grid'],delta=round(m['start']-label['target'],3),
                   gap=m['stats']['separation'],tail=m['stats']['tail_gap'],
                   shape_budget=m['stats'].get('shape_budget'),rapid=verdict.rapid_supported(m),reasons=m['reasons'])
    return row


def readings(group,bank):
    for i,(query,label) in enumerate(group):
        tab = {g:{k:t[i,k] for k in query} for g,t in bank.items()}
        g = label['source']
        omitted = {k:t.filter(lambda starts: abs(starts-label['target'])>DAY) for k,t in tab[g].items()}
        yield dict(label,all=report(tab,label),known=report({g:tab[g]},label),
                   masked=report({g:omitted},label),
                   wrong=[report({key:row},label) for key,row in tab.items() if key!=g])


def summarize(rows):
    for nm in ['all','known','masked','wrong']:
        data = ([z for r in rows for z in r[nm]] if nm=='wrong' else [r[nm] for r in rows])
        print(nm,len(data),*[sum(r[key] for r in data) for key in ('raw_correct','correct','wrong')],flush=True)


def run(root,output,seed,count,lengths,workers,retain=None):
    rows = []
    output.parent.mkdir(parents=True,exist_ok=True)
    t0 = monotonic()
    for n in lengths:
        group = list(bounded_map(sample,[(i,n,seed,root) for i in range(count)],workers))
        print(n,'measured',sum(bool(q) for q,_ in group),round(monotonic()-t0,1),flush=True)
        tables = harmonic_pairs.trials(root,group)
        if retain is not None:
            retain(n,group,tables)
        batch = list(readings(group,tables))
        del tables
        rows.extend(batch)
        out = output.with_suffix('.tmp')
        out.write_text(json.dumps(rows,allow_nan=False,separators=(',',':'),default=float))
        out.replace(output)
        print(n,'elapsed',round(monotonic()-t0,1),'raw, reported, wrong',flush=True)
        summarize(batch)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--lengths',type=int,nargs='+',default=[10,12,15,20,24,30])
    p.add_argument('--count',type=int,default=128)
    p.add_argument('--seed',type=int,default=61097454)
    p.add_argument('--workers',type=int,default=3)
    run(**vars(p.parse_args()))
