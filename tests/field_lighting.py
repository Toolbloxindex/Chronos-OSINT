"""Add artificial flicker to DEV camera observations, then search.

These are stimulus recovery tests. Only the background brightness,
presentation timing and camera motion are real. No stimulus dates
correspond to the original recording dates by design. With 'mixed',
a second illumination phase and a partially shaded background simulate
different mains phases in the same room. The installation must have
the Commons, VISION and ADVIO numeric calibration captures (SOURCES.md).
"""
from pathlib import Path
from functools import lru_cache
from time import monotonic
import argparse
import json

import numpy as np
from scipy import ndimage as ndi

from archive import EUROPE
from bank import bounded_map
import light
import controls
import harmonic_pairs
import verdict

SCENES = ('D01','D06','D07','D23','190616919','191113233','191115301','194993217',
          '76711861','A01','A11','A13')
LEVELS = (.0008,.002,.005,.012,.03)


@lru_cache(maxsize=2)
def background(key):
    folder = 'vision' if key.startswith('D') else 'advio' if key.startswith('A') else 'measurements'
    with np.load(Path('research')/folder/(key+'.npz'),allow_pickle=False) as z:
        return z['a'],z['t']


def apply_stimulus(k,j,n,seed,profile,root):
    key = SCENES[k]
    rng = np.random.default_rng([k,j,n,seed])
    m,t = background(key)
    start = max(0,int(rng.uniform(0,min(max(t[-1]-n-.4,0.),55.))))
    a = t.searchsorted(start)
    b = t.searchsorted(t[a]+n)
    x = m[a:b].astype('f')/256
    t = t[a:b]-t[a]
    if t[-1]<n-.35:
        raise ValueError('Short background '+key)
    _,rate,residual = light.clock(t)
    tick = np.r_[0,np.cumsum(np.maximum(1,np.rint(np.diff(t)*rate)))]
    clock = np.polyval(np.polyfit(tick,t,1),tick)
    if np.std(clock-t)>.002 and residual>.004 and k>3:
        clock += ndi.gaussian_filter1d(t-clock,round(rate/4.))
    grid = EUROPE[(k+j)%4]
    y,target = controls.sample(grid,rng,n,root=root)
    times = np.arange(n*200+100)/200-.2
    bias = rng.normal(0.,2.)
    freq = np.interp(times,np.arange(n)+.5,y)+bias
    phase = np.cumsum(freq)/200.
    p = np.interp(clock,times,phase)
    phi = 2*np.pi*(clock*100.+p/500.+rng.random())
    vertical = bool(rng.integers(0,4))
    pitch = rng.uniform(.25,min(2.8,100./rate))*(1.-2*rng.integers(0,2))
    h = 64 if vertical else 32
    spatial = pitch*(np.arange(h)+.5)/h
    angles = phi[:,None].astype('f')+spatial[None,:].astype('f')*(2*np.pi)
    wave = np.cos(angles)
    knots = np.arange(0,n+3,3.)
    envelope = np.interp(t,knots,rng.uniform(.5,1.3,size=len(knots))).astype('f')
    gain = LEVELS[j]*envelope[:,None]
    if profile=='mixed':
        # The second source has a fixed, distinct electrical phase, with
        # its contribution changing gradually across the field of view.
        fraction = rng.uniform(.2,.8)*(1.+np.sin(np.linspace(0,2*np.pi,h)+rng.random()*4.))*.5
        wave = (1.-fraction)*wave+fraction*np.cos(angles+2*np.pi/3.)
    factor = 1.+gain*wave
    x *= factor[:,:,None] if vertical else factor[:,None,:]
    x += rng.normal(size=x.shape).astype('f')*.018
    frame = np.clip(x*256.,0,65535).astype(np.uint16)
    return frame,t,dict(seconds=n,key=key,source=grid,target=target,level=LEVELS[j],
                        axis='vertical' if vertical else 'horizontal',offset=start,
                        pitch=float(pitch),profile=profile)


def one(job):
    x,t,label = apply_stimulus(*job)
    q = light.estimate(x,t)
    measures = {'new':q}
    changed = 'test_contrast_db' in q.info
    if changed:
        measures['old'] = light.initial_measurement(x,t)
    return {k:v for k,v in measures.items() if v.quality>=verdict.SEARCH_QUALITY},dict(label,changed=changed)


def audit(galleries,seq):
    for i,(query,label) in enumerate(seq):
        row = dict(label)
        for k in ('new','old'):
            if k=='old' and not label['changed']:
                row[k] = row['new']
                continue
            table = {g:{'video':pool[i,k]} if k in query else {} for g,pool in galleries.items()}
            key = label['source']
            wrong = {g:v for g,v in table.items() if g!=key}
            masked = {g:{kind:t.filter(lambda starts: abs(starts-label['target'])>86400)
                         for kind,t in tab.items()} if g==key else tab for g,tab in table.items()}
            row[k] = {case:harmonic_pairs.score(verdict.evaluate(data),label)
                      for case,data in [('all',table),('masked',masked),('wrong_grid',wrong)]}
        yield row


def run(root,output,lengths,seed,profiles,workers):
    start = monotonic()
    out = []
    for mode in profiles:
        for n in lengths:
            if n>60 or n<15:
                raise ValueError('Use 15 to 60 seconds.')
            jobs = ((k,j,n,seed,mode,root) for k in range(len(SCENES)) for j in range(len(LEVELS)))
            seq = list(bounded_map(one,jobs,workers))
            background.cache_clear()
            print(mode,n,'changed',sum(d['changed'] for _,d in seq),round(monotonic()-start,1),flush=True)
            bank = harmonic_pairs.trials(root,seq)
            rows = list(audit(bank,seq))
            del bank
            out.extend(rows)
            tmp = output.with_suffix('.tmp')
            tmp.write_text(json.dumps(out,allow_nan=False,separators=(',',':')))
            tmp.replace(output)
            for name in ['old','new']:
                print(mode,n,name,'raw',sum(r[name]['all']['raw_correct'] for r in rows),
                      'correct',sum(r[name]['all']['correct'] for r in rows),
                      'wrong',*[sum(r[name][case]['wrong'] for r in rows)
                                for case in ('all','masked','wrong_grid')],round(monotonic()-start,1),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--lengths',type=int,nargs='+',default=[60,45,30,24,15])
    p.add_argument('--seed',type=int,default=461312)
    p.add_argument('--profiles',nargs='+',choices=['stable','mixed'],default=['stable'])
    p.add_argument('--workers',type=int,default=2)
    run(**vars(p.parse_args()))
