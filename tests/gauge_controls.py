"""Wrong-region 60 Hz trials on Han lab phones and synthetic recordings.

Use after gauge_benchmark.py and the corresponding research imports.
Negative controls include a different 60 Hz country and genuinely different
60 Hz interconnections. Reference-derived simulations check mechanics only.
"""
import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
from bank import blocks
from gauge_benchmark import ROOT, AREAS, BASE, GRIDS
import instrument
import phones
import verdict
import retrieve
import camera
import controls


def artificial(seconds, rng, count, source='na'):
    items = {g:[(b.start,b.load()) for b in blocks(g,ROOT/'archive')] for g in AREAS}
    for i in range(count):
        g = AREAS[(i+i//4)%4]
        if source=='na':
            # Avoid preferentially drawing from the most complete regions.
            for _ in range(500):
                start, y=items[g][rng.integers(3)]
                j = rng.integers(24,len(y)-seconds-24)
                raw = y[j:j+seconds].astype(float)
                if np.max(abs(raw))<=50 and raw.std()>1:
                    break
            else:
                raise RuntimeError('No valid interval')
            label = int(start+j)
        else:
            g = 'gb'
            raw, label = controls.sample(g, rng, seconds)
        x,m = controls.audio(raw, rng, i, (i%2==0), hz=60)
        fps = (30,25,60,30,24,60)[i%6]
        profile = ('steady','drift','pan','steady','unlit')[i%5]
        a,t,v = camera.camera(raw, rng, fps, profile, carrier=120, axis=int(i%7==6))
        yield (x,(a,t)), dict(id=i, source=g, start=label, fps=fps, profile=profile, clean=i%2==0)


def handsets(seconds):
    for (name,pos), streams in phones.clips(BASE/'research/measurements',seconds,'phones',2):
        yield streams,dict(id=name.split('_')[0], source='kr', start=0, offset=pos)


def assess(choices, mode, label, areas):
    d = verdict.evaluate({g:choices[g] for g in areas}, None if mode=='auto' else {mode})
    best=d['best']
    if not best:
        return dict(report=False,raw=False,false=False)
    ok=best['grid']==label['source'] and abs(best['start']-label['start'])<=5
    return dict(report=bool(d['accepted']), raw=bool(ok), false=bool(d['accepted'] and not ok),
                chosen=best['grid'], gap=round(best['stats']['separation'],4),
                tail=round(best['stats']['tail_gap'],4), reasons=d['reasons'])


def run(output, count, seed, studies, lengths):
    start=monotonic()
    for g in AREAS:
        GRIDS.setdefault(g,g)
    runs=[]
    for study in studies:
        for n in lengths:
            if study=='kr' and n>120:continue
            entries = handsets(n) if study=='kr' else artificial(n,np.random.default_rng(seed+n*123),count,study)
            same=[]
            signals={}
            for i,(streams,meta) in enumerate(entries):
                qs,av,desc,failed=phones.prepare(streams)
                signals.update({(i,k):v for k,v in qs.items()})
                same.append(dict(study=study, seconds=n, keys=list(qs), **meta))
            tables={g:retrieve.search_grid(signals,g,ROOT/'archive',workers=3) for g in AREAS}
            for i,meta in enumerate(same):
                choices={g:{k:t[i,k] for k in meta['keys']} for g,t in tables.items()}
                for key in ('audio','video','auto'):
                    meta[key]=assess(choices,key,meta,AREAS)
                    if study=='na':
                        subset=[g for g in AREAS if g!=meta['source']]
                        meta[key+'_missing']=assess(choices,key,meta,subset)
            runs.extend(same)
            tmp=output.with_suffix('.tmp')
            tmp.write_text(json.dumps(runs,separators=(',',':'),allow_nan=False))
            tmp.replace(output)
            print(study,n,len(same),round(monotonic()-start,1),
                  [(key,sum(r[key]['raw'] for r in same),sum(r[key]['report'] for r in same),
                   sum(r[key]['false'] for r in same),sum(r.get(key+'_missing',{}).get('report',0) for r in same))
                   for key in ('audio','video','auto')],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--count',type=int,default=16)
    p.add_argument('--seed',type=int,default=1290123)
    p.add_argument('--studies',nargs='+',choices=['kr','na','gb'],default=['kr','na','gb'])
    p.add_argument('--lengths',nargs='+',type=int,default=[15,20,30,45,60,90,120,180])
    run(**vars(p.parse_args()))
