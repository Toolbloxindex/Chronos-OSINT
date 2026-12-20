"""Stress-test loss of electrical hum near the start or end of a clip.

The room noise and fading signals are simulated. The frequency curve is a
real interval from the chosen archive. The decisions must locate the start
of the original clip, including a discarded opening section.
"""
import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np

from bank import bounded_map
from capture import FS
import controls
import harmonic_pairs
import hum
from instrument import EUROPE
from interference import assess
from traces import WeakSignal
import verdict


def affected(y,rng,i):
    n = len(y)
    base = harmonic_pairs.microphone(y,rng,'high' if i%3==0 else 'standard')
    t = np.arange(n*FS)/FS
    front = i%2==0
    length = int(rng.uniform(.09,.31)*n)
    w = 1/(1+np.exp(np.clip(((t if front else n-t)-length)*3.5,-50,50)))
    rival = rng.normal(size=len(base)).astype('f')*.15
    if i%6>1:
        f = 50.*rng.choice([1,2,4,8])+rng.normal(0.,.04)
        angle = 2*np.pi*f*t
        if i%6>3:
            angle += .22*np.sin(2*np.pi*t/3)
        rival += rng.uniform(.02,.12)*np.sin(angle+rng.random()*np.pi)
    return (base*(1.-w)+rival*w).astype('f'),length,front


def scenario(job):
    i,n,seed,root = job
    rng = np.random.default_rng([n,i,seed])
    g = EUROPE[i%len(EUROPE)]
    y,target = controls.sample(g,rng,n,root=root)
    x,length,front = affected(y,rng,i)
    try:
        current = hum.estimate(x)
    except WeakSignal:
        current = None
    changed = bool(current and current.info.get('hum_fade'))
    if changed:
        previous = hum.measure_hum(x,50,True)
    else:
        previous = current

    def trace(q):
        return {'audio':q} if q and q.quality>=verdict.SEARCH_QUALITY else {}

    return trace(previous),trace(current),dict(
        source=g,target=target,index=i,n=n,length=length,front=front,
        chosen=[current.start,current.start+current.seconds] if current else None,changed=changed)


def run(root,output,seed,count,lengths,workers):
    start = monotonic()
    results = []
    for n in lengths:
        jobs = [(i,n,seed,root) for i in range(count)]
        seq = list(bounded_map(scenario,jobs,workers))
        print(n,'changed',sum(d['changed'] for _,_,d in seq),flush=True)
        queries = ([(q,None) for q,_,d in seq]
                   +[(r,None) for _,r,d in seq if d['changed']])
        tab = harmonic_pairs.trials(root,queries)

        def apply(k,d):
            data = {g:{name:r[k,name] for name in queries[k][0]} for g,r in tab.items()}
            return assess(data,d)

        rows = []
        j = len(seq)
        for i,(q,r,d) in enumerate(seq):
            old = apply(i,d)
            if d['changed']:
                new = apply(j,d)
                j += 1
            else:
                new = old
            rows.append(dict(d,old=old,new=new))
        for kind in ['old','new']:
            print(n,kind,'raw and correct',
                  *[sum(d[kind]['all'][c] for d in rows) for c in ['raw_correct','correct']],
                  'wrong',*[sum(d[kind][c]['wrong'] for d in rows) for c in ['all','masked','wrong_grid']],
                  'elapsed',round(monotonic()-start,1),flush=True)
        results += rows
        output.parent.mkdir(parents=True,exist_ok=True)
        output.write_text(json.dumps(results,allow_nan=False,separators=(',',':')))
        del tab


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--count',type=int,default=44)
    p.add_argument('--lengths',nargs='+',type=int,default=[75,90,60,45])
    p.add_argument('--seed',type=int,default=6824393)
    p.add_argument('--workers',type=int,default=3)
    run(**vars(p.parse_args()))
