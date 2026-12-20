"""ENF-WHU reference-voltage controls, separate from all media trials.

The short and full-day potential measurements can share a sensor. This
tests the search under favourable signal conditions. It is not a test of
a microphone or of spatial transfer. Development uses IDs 1–42 against
19 days. The held-out control uses IDs 43–130 against all 28 days.
"""
import argparse
from dataclasses import replace
from pathlib import Path
import json
from time import monotonic

import numpy as np
from bank import bounded_map
from fetch_whu import GROUPS
from whu_truth import frequency
from microphones import SPACING
from hum import direct_carrier, confirmation, fast_carrier
from traces import Trace
import halves
import retrieve
import verdict
import rolling


def voltage(path, n, offset=0):
    data = np.load(path,allow_pickle=False)
    obs = data[offset*10:(offset+n)*10].astype('D')
    if len(obs)!=10*n or np.median(abs(obs))<=0:
        return None
    obs /= np.median(abs(obs))
    fit = direct_carrier(obs,1,1.)
    if fit is None:
        return None
    y,sigma,noise = fit
    aux = confirmation(y,obs[:,None],np.array([1]))
    coherent = float((1-aux[-1][0]/aux[-2][0]).clip(0,1))
    # No microphone present. The nominal level bypasses only the weak
    # sound check. Preserve the observed phase and measured coherence.
    return Trace('audio',y,dict(method='Voltage control',db=20.,coherence=coherent,
                 phase_noise=noise),np.full(n,coherent),1.,sigma=sigma,phasors=aux,
                 rapid=fast_carrier(obs,1,noise))


def build(root, test=False):
    for j,key in enumerate(GROUPS if test else GROUPS[:19]):
        raw,gaps = frequency(root/'H1_ref_one_day'/f'{key}_ref.npy')
        # A phase difference is centred between adjacent 100 ms bins.
        # Integrate each half on a 100 ms lattice with half-weight edges.
        v = (raw[:-1]+raw[1:])*.5
        use = len(v)//10*10
        x = v[:use].reshape(-1,2,5).mean(-1)
        y = np.rint(x.mean(1)).astype('i2')
        valid = ~((gaps[:-1]|gaps[1:])[:use].reshape(-1,10).any(1))
        valid[0] = False
        code = halves.encode(y,*x.T,valid)
        y[~valid] = 32767
        yield j*SPACING,y,code


def search(query,gallery,workers):
    plans = {i:retrieve.plan(q) for i,q in query.items() if q}
    def block(row):
        start,raw,code = row
        bands = {}
        results = {}
        for i,p in plans.items():
            if p.sigma not in bands:
                bands[p.sigma] = rolling.filtered(raw,retrieve.fir(p.sigma))
            x,bad = bands[p.sigma]
            t = retrieve.search_prepared(start,x,bad,0,p,k=64,raw=raw)
            if t.raw is not None:
                t.detail = np.lib.stride_tricks.sliding_window_view(
                    code,p.trace.seconds)[t.starts.astype(int)-start]
            results[i] = t
        return results
    result = {i:[] for i in plans}
    for batch in bounded_map(block,gallery,workers):
        for i,t in batch.items():
            result[i].append(t)
    return result


def decide(parts,skip=None):
    combined = retrieve.Table.empty(parts[0].plan)
    for j,t in enumerate(parts):
        if j != skip:
            combined.merge(t)
    out = {}
    for rate,tab in [('whole',replace(combined,detail=None)),('half',combined)]:
        m = retrieve.ranked(tab)
        reasons,_,_ = verdict.checks(m)
        s = m['stats']
        out[rate] = dict(start=m['start'],count=m['count'],gap=s['separation'],
                         tail=s['tail_gap'],budget=s.get('shape_budget'),
                         detailed=s.get('alignment_step_s')==.5,passed=not reasons,
                         reasons=reasons,error=s['fit'],r=s['changes'])
    return out


def run(output,root,lengths,offsets,workers,cohort='dev'):
    test = cohort=='test'
    ids = range(43,131) if test else range(1,43)
    gallery = list(build(root,test))
    results = []
    start = monotonic()
    for n in lengths:
        part = []
        for offset in offsets:
            qs = {i:voltage(root/'H1_ref'/f'{i:03}_ref.npy',n,offset) for i in ids}
            tables = search(qs,gallery,workers)
            full = {i:decide(ts) for i,ts in tables.items()}
            truth = json.loads((root/'truth.json').read_text())
            for i in qs:
                r = dict(id=i,offset=offset,length=n,full=full.get(i,{}))
                if i in full:
                    target = truth[str(i)]
                    assert target['split']==('held-out' if test else 'development')
                    correct = target['index']*SPACING+target['seconds']+offset
                    for row in full[i].values():
                        row.update(delta=round(row['start']-correct,3))
                    r['omitted'] = decide(tables[i],target['index'])
                part.append(r)
        for rate in ('whole','half'):
            reports = [(row['full'][rate],row['omitted'][rate]) for row in part if row['full']]
            good = lambda row:abs(row['delta'])<=2.
            print(n,rate,len(part),len(reports),'raw',sum(good(r) for r,_ in reports),
                  'reported',sum(good(r) and r['passed'] for r,_ in reports),
                  'wrong',sum(not good(r) and r['passed'] for r,_ in reports),
                  'false omitted',sum(s['passed'] for _,s in reports),round(monotonic()-start,1),flush=True)
        results.extend(part)
        temp=output.with_suffix('.tmp')
        temp.write_text(json.dumps(results,separators=(',',':'),allow_nan=False))
        temp.replace(output)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--root',type=Path,default=Path('research/whu'))
    p.add_argument('--cohort',choices=['dev','test'],default='dev')
    p.add_argument('--lengths',type=int,nargs='+',default=[10,12,15,20,24,30])
    p.add_argument('--offsets',type=int,nargs='+',default=[0,43,123,180])
    p.add_argument('--workers',type=int,default=3)
    run(**vars(p.parse_args()))
