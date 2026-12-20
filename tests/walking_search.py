"""Regenerate moving-camera controls and run the complete archive search.

Measurements are fully simulated from measured historical frequencies.
Use --ablate for a paired comparison against the earlier geometric method.
Search is exhaustive within each listed grid, including a leave-region-out
repeat. There is no reference waveform in either negative scene profile.
"""
import argparse
import json
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import numpy as np
from archive import DEFAULT, EUROPE
import controls
import corridor
import instrument
import motion
import retrieve
import verdict
import walking


def scenes(seed, n, count, sources, profiles):
    rng = np.random.default_rng(seed+1200*n)
    for i in range(count):
        fps = (30., 60., 30000/1001, 60000/1001, 24., 30.)[i%6]
        grid = sources[(i+i//6)%len(sources)]
        y, expected = controls.sample(grid, rng, n)
        for k in profiles:
            render = corridor.render if k in corridor.PROFILES else walking.render
            a, t, details = render(y, rng, fps, k, portrait=(i%7 == 6))
            yield (a,t), dict(id=i,source=grid,start=int(expected),seconds=n,**details)


def score(meta, tables, slow):
    outcome = verdict.across_rates(tables, slow)
    b = outcome['best']
    ok = bool(b and meta['profile'] in ('walk','mixed','hall','offices','lift') and b['grid']==meta['source']
              and abs(b['start']-meta['start']) <= 5.)
    row = dict(reported=bool(outcome['accepted']), raw=ok, wrong=bool(outcome['accepted'] and not ok))
    if b:
        row.update(grid=b['grid'], error=round(float(b['start']-meta['start']),2),
                   checks=instrument.compact(b,0)['checks'], reasons=outcome['reasons'])
    return row


def trial(records, grids, root):
    qs = {i:q for i,(_,q) in enumerate(records) if q is not None and q.quality>=.23}
    slow = {}
    tables = {g:retrieve.search_grid(qs,g,root,sparse=slow) for g in grids}
    for i,(meta,q) in enumerate(records):
        tab = {g:{'video':rows[i]} for g,rows in tables.items() if i in rows}
        sec = {'video':slow[i]} if i in slow else {}
        others = {g:t for g,t in tab.items() if g != meta['source']}
        metadata = q.summary() if q is not None else None
        known = {meta['source']: tab[meta['source']]} if meta['source'] in tab else {}
        yield dict(meta, signal=metadata, full=score(meta,tab,sec),
                   known=score(meta,known,sec if meta['source']=='de' else {}),
                   missing=score(meta,others,{} if meta['source']=='de' else sec))


def run(output, count, seed, lengths, sources, grids, profiles, ablate, root):
    start = monotonic()
    report=[]
    for n in lengths:
        records = []
        for frames,meta in scenes(seed,n,count,sources,profiles):
            a=instrument.measure(frames=frames)[0].get('video')
            records.append((dict(meta, version='current'), a))
            if ablate:
                if a and a.info.get('moving'):
                    with patch.object(motion,'estimate',return_value=None):
                        a=instrument.measure(frames=frames)[0].get('video')
                records.append((dict(meta,version='geometry'), a))
        print(n,'measured',len(records),'in',round(monotonic()-start,1),flush=True)
        passed = list(trial(records,grids,root))
        report.extend(passed)
        tmp = output.with_suffix('.tmp')
        tmp.write_text(json.dumps(report,separators=(',',':'),allow_nan=False))
        tmp.replace(output)
        for profile in profiles:
            for name in ('current','geometry'):
                rows = [r for r in passed if r['version']==name and r['profile']==profile]
                if not rows:continue
                print(n,profile,name,len(rows),'raw',sum(r['full']['raw'] for r in rows),
                      'reported',sum(r['full']['reported'] for r in rows),
                      'wrong',sum(r['full']['wrong'] for r in rows),
                      'wrong area',sum(r['missing']['wrong'] for r in rows),
                      'known wrong',sum(r['known']['wrong'] for r in rows),
                      'elapsed',round(monotonic()-start,1),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--root',type=Path,default=DEFAULT)
    p.add_argument('--count',type=int,default=12)
    p.add_argument('--seed',type=int,default=768304)
    p.add_argument('--ablate',action='store_true')
    p.add_argument('--lengths',type=int,nargs='+',default=[60,90,120,180])
    p.add_argument('--sources',nargs='+',choices=EUROPE,default=['gb','nordic'])
    p.add_argument('--grids',nargs='+',choices=EUROPE,default=['gb','nordic'])
    p.add_argument('--profiles',nargs='+',choices=walking.PROFILES+corridor.PROFILES,default=walking.PROFILES)
    run(**vars(p.parse_args()))
