"""Audit Metal against the independent CPU path on complete European archives."""
import argparse
import json
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import numpy as np

import accelerator
import archive
import bank
import capture
import hum
import instrument
import retrieve

BASE = Path(__file__).resolve().parents[1]


def examples(full):
    path = BASE/'examples/tone.wav'
    x = capture.decode(path,capture.describe(path)[0]['audio'],0,24)
    yield 'tone',instrument.measure(x=x)[0]['audio']
    with np.load(BASE/'examples/room.npz') as data:
        frames = data['a'].repeat(4,axis=1).repeat(4,axis=2), data['t']
    yield 'room',instrument.measure(frames=frames)[0]['video']
    if full:
        x = np.load(BASE/'research/whu8/H1/017.npy',mmap_mode='r')
        for n in (45,90,120,180):
            yield f'whu{n}',hum.estimate(x[:n*8000].astype('f')/32768)


def compare(chunk, plans):
    start,raw,overlap,hz = chunk
    assert hz==1
    rows = []
    filters = {}
    for key,p in plans.items():
        gpu = retrieve.search_accelerated(start,raw,overlap,p,28)
        if p.sigma not in filters:
            filters[p.sigma] = retrieve.prepare_band(raw,hz,p)
        r,b = filters[p.sigma]
        cpu = retrieve.search_prepared(start,r,b,overlap,p,28,raw)
        if gpu is None:
            rows.append(dict(case=key, start=start, fallback=True, starts=cpu.count))
            continue
        _,u,v = np.intersect1d(cpu.starts,gpu.starts,return_indices=True)
        a,b = len(cpu.starts),len(gpu.starts)
        assert cpu.count==gpu.count, (start,key,cpu.count,gpu.count)
        assert cpu.raw is None and gpu.raw is None or np.array_equal(cpu.raw[u],gpu.raw[v])
        assert a==b, (start,key,a,b)
        first = not a or cpu.starts[cpu.scores.argmax()]==gpu.starts[gpu.scores.argmax()]
        gap = (0. if a<2 else float(gpu.scores.max()-np.partition(gpu.scores,-2)[-2]))
        rows.append(dict(case=key,start=start,starts=cpu.count,retained=a,
                         shared=len(u), first_equal=bool(first), gpu_gap=gap,
                         largest_ref_change=float(np.max(abs(cpu.refs[u]-gpu.refs[v]),initial=0)),
                         largest_score_change=float(np.max(abs(cpu.scores[u]-gpu.scores[v]),initial=0))))
    return rows


def audit(root, q):
    plans = {k:retrieve.plan(v) for k,v in q.items()}
    rows = []
    for grid in archive.EUROPE:
        start = monotonic()
        blocks = list(bank.blocks(grid,root))
        for j,parts in enumerate(bank.bounded_map(lambda x:compare(x,plans),
                                                   bank.intervals(blocks,224),4)):
            rows.extend(dict(grid=grid,block=j,**p) for p in parts)
        print(grid, len(blocks), round(monotonic()-start,3), flush=True)
    accelerator.clear()
    totals = []
    for key in q:
        all_rows = [r for r in rows if r['case']==key]
        good = [r for r in all_rows if not r.get('fallback')]
        moved = [r for r in good if not r['first_equal']]
        t = dict(case=key,blocks=len(all_rows),fallbacks=len(all_rows)-len(good),
                 checked_starts=sum(r['starts'] for r in good),retained=sum(r['retained'] for r in good),
                 shared=sum(r['shared'] for r in good),changed_first=len(moved),
                 largest_changed_first_gap=max((r['gpu_gap'] for r in moved),default=0),
                 max_ref_difference=max(r['largest_ref_change'] for r in good),
                 max_score_difference=max(r['largest_score_change'] for r in good))
        print(t,flush=True)
        totals.append(t)
    return dict(totals=totals,changes=[r for r in rows if r.get('fallback') or not r['first_equal']
                                     or r['shared']!=r['retained']])


def bench(root,q,repeats):
    baseline, rows = {},[]
    for iteration in range(repeats):
        for label in ('cpu','metal')[::(-1)**iteration]:
            with patch.object(accelerator,'available',return_value=label=='metal'):
                for name,t in q.items():
                    before=monotonic()
                    r=instrument.compare({t.kind:t}, {'grid':'eu'},root,exhaustive=True)
                    dt=monotonic()-before
                    signature=dict(decision=r['decision'],peak=r['channels'][t.kind]['leading_start_utc'],
                                   grid=r['channels'][t.kind]['grid'],counts=r['starts_by_grid'],
                                   sparse=r['four_second_starts'])
                    assert baseline.setdefault(name,signature)==signature,(baseline[name],signature)
                    row=dict(case=name,seconds=round(dt,5),iteration=iteration,engine=label)
                    print(row,flush=True)
                    rows.append(row)
    return dict(results=baseline,measurements=rows)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--root',type=Path,default=archive.DEFAULT)
    parser.add_argument('--whu',action='store_true',help='Include the WHU development microphone.')
    parser.add_argument('--timing',type=int,default=0,help='Time these runs instead of comparing every retained window.')
    args=parser.parse_args()
    if not accelerator.available():
        raise SystemExit('Metal unavailable. Use ./chronos check.')
    inputs=dict(examples(args.whu))
    result=bench(args.root,inputs,args.timing) if args.timing else audit(args.root,inputs)
    args.out.write_text(json.dumps(result,indent=2)+'\n')
