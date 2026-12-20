"""Mix independent public ambience with real ENF-WHU microphone excerpts.

Each recording keeps one background and start position at every level.
The dB axis compares RMS of the entire ambient recording to RMS of the
entire microphone recording. It is not a calibrated sound pressure level
or a signal-to-hum ratio. No mixture is written to disk. Recordings overlap
with the ordinary microphone benchmark and backgrounds repeat.
"""
import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np

from bank import bounded_map
from capture import FS
import microphones as bench
from instrument import measure

BEDS = ('aporee_28788_33161', 'aporee_39464_45112', 'aporee_55531_63474')


def normalize(a):
    x = np.asarray(a, dtype='f').reshape(len(a), -1).mean(1)
    x -= x.mean()
    level = np.sqrt(np.mean(x*x))
    if not level > 0. or not np.isfinite(level):
        raise ValueError('The test requires two non-silent recordings.')
    return x/level


def mixture(x, y, db):
    """Mono sum with no clipping or dynamics processing."""
    if len(x) != len(y):
        raise ValueError('Both sources must have the same number of samples.')
    u = normalize(x)
    if db is not None:
        u += normalize(y)*10.**(db/20.)
    return (.8/np.max(abs(u)))*u


def run(output, cohort, lengths, levels, workers, seed, captures=Path('research')):
    test = cohort=='test'
    ids = list(range(43,131) if test else range(1,43))
    back = []
    for name in BEDS:
        with np.load(captures/'aporee'/(name+'.npz'), allow_pickle=False) as f:
            if int(f['fs'])!=FS:
                raise ValueError('Ambience sample rate is different.')
            back.append(f['x'])
    gallery = list(bench.references(captures/'whu',bench.GROUPS if test else bench.GROUPS[:19]))
    output.parent.mkdir(parents=True, exist_ok=True)
    t0 = monotonic()
    report = []
    for n in lengths:
        if n>120 or n<30:
            raise ValueError('Use 30 to 120 seconds.')
        windows = []
        order = np.random.default_rng(seed).permutation(len(ids)) % len(back)
        for i,k in zip(ids,order):
            y = back[k]
            start = int(np.random.default_rng([seed,i,n]).integers(len(y)-n*FS+1))
            p = captures/'whu8/H1'/f'{i:03}.npy'
            windows.append((p,int(k),start))
        for db in [None]+levels:
            def observe(item):
                path,k,s = item
                x = np.load(path,allow_pickle=False,mmap_mode='r')[:n*FS]
                a = mixture(x,back[k][s:s+n*FS],db)
                q = measure(x=a)[0].get('audio')
                return q if q is not None and q.quality>=.23 else None
            traces = list(bounded_map(observe,windows,workers))
            parts = bench.search(traces,gallery,workers)
            decisions = list(bounded_map(bench.merge,parts,workers))
            truth = json.loads((captures/'whu/truth.json').read_text())
            batch = []
            for i,(_,k,s),q,tables,result in zip(ids,windows,traces,parts,decisions):
                target = truth[str(i)]
                omitted = bench.merge(tables,target['index'])
                batch.append(dict(record=i,length=n,negative=False,bed=BEDS[k],sample=s,
                                  added_db=db,diagnostic=q.summary() if q else None,
                                  full=bench.score(result,target),excluded=bench.score(omitted)))
            report.extend(batch)
            tmp = output.with_suffix('.tmp')
            tmp.write_text(json.dumps(report,separators=(',',':'),allow_nan=False))
            tmp.replace(output)
            print(n,db,round(monotonic()-t0,1),bench.summary(batch),flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--cohort',choices=['dev','test'],default='dev')
    p.add_argument('--lengths',type=int,nargs='+',default=[60,90,120])
    p.add_argument('--levels',type=float,nargs='+',default=[-6,0,6])
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--seed',type=int,default=5430922)
    run(**vars(p.parse_args()))
