"""Deterministic controls built from real grid histories and simulated carriers.

The development challenge deliberately searches the wrong region. Synthetic
test audio is regenerated in memory. Do not mix these results with real media.
"""
from pathlib import Path
import argparse
import json
import time

import numpy as np
from scipy import ndimage as ndi

import hum
import retrieve
import verdict
from bank import parse_day, blocks
from capture import FS
from traces import WeakSignal
from instrument import compact


def sample(grid, rng, seconds, before='2024-01-01', root=None):
    earliest = '2014-01-01' if grid=='ie' else '2016-01-01'
    args = {} if root is None else dict(root=root)
    choices = list(blocks(grid, begin=parse_day(earliest), end=parse_day(before), **args))
    if not choices:
        raise ValueError(f'No reference data for {grid}.')
    for _ in range(500):
        block = choices[rng.integers(len(choices))]
        y = block.load()
        i = rng.integers(30, len(y)-seconds-30)
        v = y[i:i+seconds].astype(float)
        if np.max(abs(v)) <= 200 and v.std() > 1:
            return v, int(block.start+i)
    raise RuntimeError('No valid reference interval.')


def audio(y, rng, index, clean, hz=50):
    """Continuous phase, stepped one-second references, unknown clock and noise."""
    n = len(y)*FS
    t = np.arange(n)/FS
    bias = float(rng.normal(0, 3.2))
    waveform = np.interp(t + rng.uniform(-.45, .45), np.arange(len(y))+.5, y)
    phase = 2*np.pi*(t*hz+np.cumsum(waveform+bias)/(1000*FS))
    if clean:
        h = int(rng.choice([1, 2, 4, 6, 8]))
        harmonics, ratios = [h], [1.]
        level = float(rng.choice([0, 12, 27, 38]))
    else:
        count = int(rng.integers(1, 6))
        harmonics = [2, *rng.choice([1, 4, 6, 8, 10, 14, 16, 20, 26, 34], size=count-1, replace=False)]
        ratios = [1., *rng.uniform(.06, .48, count-1)]
        level = float(rng.choice([-25, -19, -13, -7, -3]))
    gain = 1.
    if not clean:
        amplitude = rng.uniform(.25, 1.15, len(y)//4+2)
        gain = np.interp(t, np.arange(len(amplitude))*4, amplitude)
        if index % 3 == 2:
            phase += rng.normal(0, .45)*(t > rng.uniform(.2, .8)*len(y))
    x = rng.standard_normal(n)*10**(-level/20)
    for h, amp in zip(harmonics, ratios):
        x += gain*amp*np.sin(h*phase+rng.uniform(-np.pi, np.pi))
    x *= .8/max(1., abs(x).max())
    return x.astype('f'), dict(bias=bias, level_db=level, harmonics=list(map(int, harmonics)))


def trials(lengths, count, seed, source, clean):
    rng = np.random.default_rng(seed)
    for n in lengths:
        for i in range(count):
            grid = source if source else ('de' if i%2 == 0 else 'nordic')
            y, label = sample(grid, rng, n)
            x, meta = audio(y, rng, i, clean)
            try:
                trace = hum.estimate(x)
            except WeakSignal:
                trace = None
            yield trace, dict(i=i, n=n, label=label, source=grid, clean=clean, **meta)


def evaluate(trial, grids, workers=3):
    results = []
    queries = {k:trace for k,(trace,meta) in enumerate(trial) if trace is not None}
    tables = {grid:retrieve.search_grid(queries, grid, workers=workers) for grid in grids}
    for k,(trace,meta) in enumerate(trial):
        row = dict(meta, grids=list(grids), accepted=False)
        if trace is not None:
            decision = verdict.evaluate({g:{'audio':t[k]} for g,t in tables.items()})
            best = decision['best']
            if best:
                row.update(accepted=bool(decision['accepted'] and trace.quality >= .23),
                           match=compact(best,0), info=trace.summary(),
                           correct=bool(best['grid']==meta['source'] and abs(best['start']-meta['label'])<=5),
                           delta=round(best['start']-meta['label'],2))
        results.append(row)
    return results


def run(output, count=20, positive=False, workers=3, seed=51482):
    start = time.monotonic()
    results = []
    output.parent.mkdir(exist_ok=True, parents=True)
    for clean in (True, False):
        lengths = [10, 12, 15, 20, 30, 45, 60] if clean else [15, 30, 45, 60, 90, 120, 180]
        for n in lengths:
            source = 'gb' if positive else None
            query = list(trials([n], count, seed+n+int(clean)*1000, source, clean))
            rows = evaluate(query, ['gb'], workers)
            results.extend(rows)
            tmp = output.with_suffix('.tmp')
            tmp.write_text(json.dumps(results, separators=(',',':'), allow_nan=False))
            tmp.replace(output)
            print('clean' if clean else 'mixed',n,count,'passed',sum(r['accepted'] for r in rows),
                  'false',sum(r['accepted'] and not r['correct'] for r in rows),
                  'raw correct',sum(bool(r.get('correct')) for r in rows),
                  'elapsed',round(time.monotonic()-start,1),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--positive',action='store_true')
    parser.add_argument('--count',type=int,default=20)
    parser.add_argument('--seed',type=int,default=51482)
    parser.add_argument('--workers',type=int,default=3)
    run(**vars(parser.parse_args()))
