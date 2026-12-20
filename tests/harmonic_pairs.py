"""Independent clocks on a multi-harmonic sound and a rolling-shutter lamp.

Simulated controls. The signals in each pair follow the same electrical
trajectory. Include a no-target search, a wrong-region search and a second
recording paired by mistake. Only the scorer receives source timestamps.
These are stress tests and never count as examples of ordinary media.
"""
from pathlib import Path
from time import monotonic
import argparse
import json

import numpy as np

from bank import bounded_map
from capture import FS
from archive import EUROPE
import accelerator
import camera
import controls
import instrument
import retrieve
import verdict


def microphone(y, rng, profile):
    t = np.arange(len(y)*FS)/FS
    f = np.interp(t+rng.uniform(-.45,.45),np.arange(len(y))+.5,y)
    f += rng.normal(0.,2.8)
    phase = 2*np.pi*(t*50.+np.cumsum(f)/(1000*FS))
    env = np.interp(t,np.arange(0,len(y)+4,4),
                    rng.uniform(.45,1.3,size=len(np.arange(0,len(y)+4,4))))
    noise = rng.normal(0.,1.,len(t))
    gain = 10.**(rng.uniform(-20,-8)/20.)
    orders = [2,4,6,8,12,16,24,34,38,44,52,60,66,74]
    x = noise.copy()
    for h in orders:
        if h>2 and rng.random()<.30:
            continue
        amplitude = (rng.uniform(.1,.65) if h>2 else 1.)*gain
        if profile=='high':
            amplitude *= .3 if 2<h<24 else 1.4
        if profile=='low' and h>16:
            continue
        if profile=='interrupted' and h>4:
            phase_jump = rng.uniform(-np.pi,np.pi)*(t>.5*len(y))
        else:
            phase_jump = 0.
        x += env*amplitude*np.cos(h*phase+phase_jump+rng.uniform(-np.pi,np.pi))
    return (.8*x/abs(x).max()).astype('f')


def make(job):
    n,i,seed = job
    rng = np.random.default_rng([n,i,seed])
    grid = EUROPE[i%len(EUROPE)]
    y,target = controls.sample(grid,rng,n)
    profile = ['high','low','interrupted','mixed','high'][i%5]
    track = microphone(y,rng,profile)
    lamp = ['steady','drift','pan'][i%3]
    fps = 30 if i%7<5 else 60
    frames,t,_ = camera.camera(y,rng,fps,lamp,axis=int(i%7==1))
    readings,_ = instrument.measure(track,(frames,t))
    qs,_ = verdict.queries({k:t for k,t in readings.items() if t.quality>=verdict.SEARCH_QUALITY})
    return qs,dict(source=grid,target=target,seconds=n,index=i,profile=profile,lamp=lamp)


def score(report, target=None):
    m = report['best']
    ok = bool(report['accepted'])
    correct = bool(target and m and m['grid']==target['source'] and
                   abs(m['start']-target['target'])<=5)
    return dict(passed=ok,correct=ok and correct,wrong=ok and not correct,
                raw_correct=correct,agreement=bool(report['agreement']),
                joint_credit=bool(ok and m.get('corroborated')),
                returned=bool(m))


def trials(archive, sequence):
    keys = [(i,k) for i,(query,_) in enumerate(sequence) for k in query]
    pool = {(i,k):sequence[i][0][k] for i,k in keys}
    galleries = {}
    try:
        for g in EUROPE:
            galleries[g] = retrieve.search_grid(pool,g,archive,workers=3)
            accelerator.clear()
    finally:
        accelerator.clear()
    return galleries


def analyze(galleries, sequence):
    results = []
    for i,(query,label) in enumerate(sequence):
        t = label['target']
        target = label['source']
        tab = {g:{k:v[i,k] for k in query} for g,v in galleries.items()}
        mask = {g:{k:(a.filter(lambda starts: abs(starts-t)>86400.) if g==target else a)
                     for k,a in rows.items()} for g,rows in tab.items()}
        wrong = {g:rows for g,rows in tab.items() if g!=target}
        result = dict(label)
        result['wide'] = 'audio' in query and query['audio'].spectrum is not None
        result['optical'] = 'video' in query and query['video'].optical is not None
        for group,bank in [('all',tab),('masked',mask),('wrong_grid',wrong)]:
            result[group] = {k:score(verdict.evaluate(bank,None if k=='auto' else {k}),label)
                             for k in ('audio','video','auto')}
        # The mismatched pair may still find one of the two recordings.
        # It must never receive joint credit. A conflict is preferable.
        j = (i+1)%len(sequence)
        if 'audio' in query and 'video' in sequence[j][0]:
            crossed = {g:{'audio':v[i,'audio'],'video':v[j,'video']} for g,v in galleries.items()}
            cross = verdict.evaluate(crossed)
            result['mismatch'] = dict(joint_credit=bool(cross['accepted'] and cross['best'].get('corroborated')),
                                      conflict=verdict.CONFLICT in cross['reasons'])
        results.append(result)
    return results


def run(root, output, count, lengths, seed, workers):
    start = monotonic()
    out = []
    for n in lengths:
        if not 30<=n<=100:
            raise ValueError('These controls require 30 to 100 s.')
        seq = list(bounded_map(make,((n,i,seed) for i in range(count)),workers))
        print('measured',n,len(seq),round(monotonic()-start,1),flush=True)
        tables = trials(root,seq)
        rows = analyze(tables,seq)
        out.extend(rows)
        partial = output.with_suffix('.tmp')
        partial.write_text(json.dumps(out,allow_nan=False,separators=(',',':')))
        partial.replace(output)
        for group in ('all','masked','wrong_grid'):
            print(n,group,count,[(k,sum(r[group][k]['passed'] for r in rows),
                                  sum(r[group][k]['wrong'] for r in rows),
                                  sum(r[group][k]['joint_credit'] for r in rows))
                                  for k in ('audio','video','auto')],round(monotonic()-start,1),flush=True)
        del tables


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--seed',type=int,default=94918381)
    p.add_argument('--count',type=int,default=24)
    p.add_argument('--lengths',type=int,nargs='+',default=[45,60,75,90])
    p.add_argument('--workers',type=int,default=2)
    run(**vars(p.parse_args()))
