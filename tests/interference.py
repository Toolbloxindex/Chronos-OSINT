"""A generated microphone with a second, independent motor or electronic tone.

At each duration, give the same electrical trace to a background of moving
room noise and a much louder pitch near a power-line harmonic. Contrast the
ordinary and competing-line estimators. Never supply the source grid or
time to the search. These are engineering controls, not phone recordings.
"""
from pathlib import Path
from unittest.mock import patch
from time import monotonic
import argparse
import json

import numpy as np

from archive import EUROPE
from bank import blocks, bounded_map, parse_day
from capture import FS
import harmonic_pairs
import hum
import instrument
import verdict


def mixture(y, rng, kind):
    n = len(y)
    x = np.arange(n*FS)/FS
    f = np.interp(x+rng.uniform(-.35,.35),np.arange(n)+.5,y)+rng.normal(0.,2.8)
    clean = 2*np.pi*(50*x+np.cumsum(f)/(1000*FS))
    knots = np.arange(0,n+3,3)
    env = np.interp(x,knots,rng.uniform(.45,1.3,size=len(knots)))
    gain = rng.uniform(.016,.14)
    audio = rng.normal(size=len(x))
    for h in (2,4,6,8,10,12,14,16,24,28,40):
        if h>2 and rng.random()<.30:
            continue
        g = (.5+rng.random())*gain*(.35 if h>14 else 1.)
        audio += g*env*np.cos(h*clean+rng.uniform(-np.pi,np.pi))
    h0 = (3,2,4,2,5,6)[kind%6]
    drift = rng.uniform(30,145)*rng.choice([-1,1])
    if kind%6==3:
        drift = 0.
    knots = np.arange(0,n+5,5)
    load = np.interp(x,knots,rng.normal(size=len(knots)))
    wobble = 8. if kind%6>3 else .25
    phase = 2*np.pi*h0*(50*x+np.cumsum(drift+load*wobble)/(1000*FS))
    amp = rng.uniform(.13,.5)
    background = amp*np.sin(phase)
    if kind%3==0:
        background += .5*amp*np.sin(phase*2)
    return audio.astype('f')*.1,(audio+background).astype('f')*.1,h0


def source(available,n,i,seed):
    grid = EUROPE[(i+i//6)%len(EUROPE)]
    rng = np.random.default_rng([n,i,seed])
    months = available[grid]
    for _ in range(500):
        block = months[rng.integers(len(months))]
        raw = block.load()
        j = rng.integers(30,len(raw)-n-30)
        y = raw[j:j+n].astype(float)
        if np.max(abs(y))<=200 and y.std()>1:
            clean,noisy,h0 = mixture(y,rng,i)
            return noisy, dict(source=grid,target=int(block.start+j),length=n,
                               index=i,interference_hz=h0*50)
    raise RuntimeError('No valid reference interval.')


def measure(signal):
    obs, _ = instrument.measure(x=signal)
    q = obs.get('audio')
    return q if q and q.quality>=verdict.SEARCH_QUALITY else None


def assess(tab, label):
    def score(data):
        v = verdict.evaluate(data)
        r = harmonic_pairs.score(v,label)
        r['multiline'] = bool(v['best'] and verdict.multiline_supported(v['best']))
        return r
    masked = {g:{k:t.filter(lambda starts: abs(starts-label['target'])>86400) for k,t in row.items()}
              if g==label['source'] else row for g,row in tab.items()}
    wrong = {g:row for g,row in tab.items() if g!=label['source']}
    return dict(all=score(tab),masked=score(masked),wrong_grid=score(wrong))


def run(root,output,count,lengths,seed,workers):
    available = {g:list(blocks(g,root,parse_day('2014-01-01'),parse_day('2024-01-01')))
                 for g in EUROPE}
    if not all(available.values()):
        raise ValueError('A full European archive is required.')
    records = []
    start = monotonic()
    for n in lengths:
        samples = [source(available,n,i,seed) for i in range(count)]
        signals = [audio for audio,_ in samples]
        q = list(bounded_map(measure,signals,workers))
        changed = [i for i,t in enumerate(q) if t and 'excluded_seed_hz' in t.info]
        with patch.object(hum,'reacquire',return_value=None):
            old = list(bounded_map(measure,[signals[i] for i in changed],workers))
        print('Measured',n,len(samples),'reacquired',len(changed),flush=True)
        queries = [({'audio':t} if t else {},None) for t in (q+old)]
        tables = harmonic_pairs.trials(root,queries)
        for i,(_,label) in enumerate(samples):
            def lookup(j):
                tab = {g:{k:pool[j,k] for k in queries[j][0]} for g,pool in tables.items()}
                return assess(tab,label)
            result = lookup(i)
            prior = lookup(count+changed.index(i)) if i in changed else result
            records.append(dict(**label,changed=i in changed,initial=prior,full=result))
        tmp = output.with_suffix('.tmp')
        tmp.write_text(json.dumps(records,allow_nan=False,separators=(',',':')))
        tmp.replace(output)
        for name in ('initial','full'):
            rows = [r[name] for r in records[-count:]]
            print(n,name,'raw',sum(r['all']['raw_correct'] for r in rows),
                  'reported',sum(r['all']['passed'] for r in rows),
                  'wrong',*[sum(r[key]['wrong'] for r in rows)
                            for key in ('all','masked','wrong_grid')],
                  round(monotonic()-start,1),flush=True)
        del tables


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--count',type=int,default=48)
    p.add_argument('--lengths',type=int,nargs='+',default=[30,45,60,75,90])
    p.add_argument('--seed',type=int,default=60325189)
    p.add_argument('--workers',type=int,default=3)
    run(**vars(p.parse_args()))
