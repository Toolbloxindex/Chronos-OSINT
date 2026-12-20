"""Reproducible matched and wrong-region controls for sound, light and fusion.

A clock and phase noise are drawn independently for each stream. A shared
electrical trajectory can produce very similar accidental matches in another
grid. These are simulated sensor measurements, never counted as real media.
"""
from pathlib import Path
import argparse
import json
from time import monotonic

import numpy as np

from bank import bounded_map
import camera
import controls
import instrument
import retrieve
import verdict


def generate(source, seed, n, count):
    rng = np.random.default_rng(seed+n*1000)
    for i in range(count):
        raw, start = controls.sample(source, rng, n)
        x, mic = controls.audio(raw, rng, i, i%2==0)
        fps = 30 if i%5<3 else 60
        profile = ['steady','pan','drift'][i%3]
        a, t, video = camera.camera(raw, rng, fps, profile, axis=int(i%7==6))
        info = dict(seconds=n, index=i, source=source, expected=start, mic=mic, camera=video)
        yield (x, (a, t)), info


def measure(pair):
    (mic, frames), info = pair
    observations, skipped = instrument.measure(mic, frames)
    qs, av = verdict.queries({k:t for k,t in observations.items() if t.quality>=.23})
    info.update(agreement=av, diagnostics={k:q.summary() for k,q in observations.items()}, skipped=skipped)
    return qs, info


def rate(r, info, search):
    b = r['best']
    error = round(float(b['start']-info['expected']), 2) if b else None
    good = b and search==info['source'] and abs(error)<=5
    return dict(passed=bool(r['accepted']), reasons=r['reasons'], correct=bool(good),
                error_s=error, wrong=bool(r['accepted'] and not good),
                channel=b['kind'] if b else None,
                checks=instrument.compact(b,0)['checks'] if b else {})


def run(output, count, lengths, source, search, seed, workers):
    start = monotonic()
    report = []
    output.parent.mkdir(exist_ok=True, parents=True)
    for n in lengths:
        records = list(bounded_map(measure, generate(source,seed,n,count), min(workers,2)))
        signals = {(i,k):q for i,(queries, _) in enumerate(records) for k,q in queries.items()}
        slower = {}
        all_tables = retrieve.search_grid(signals, search, workers=workers, sparse=slower)
        section = []
        for i, (qs, info) in enumerate(records):
            full = {search: {k:all_tables[i,k] for k in qs}}
            slow = {k:slower[i,k] for k in qs if (i,k) in slower}
            reports = {mode: verdict.across_rates(full, slow, None if mode=='auto' else {mode})
                       for mode in ('audio','video','auto')}
            info['search'] = search
            for key, r in reports.items():
                info[key] = rate(r, info, search)
            section.append(info)
        report.extend(section)
        tmp = output.with_suffix('.tmp')
        tmp.write_text(json.dumps(report, separators=(',', ':'), allow_nan=False))
        tmp.replace(output)
        print(source, search, n, len(section), 'seconds spent', round(monotonic()-start,1), flush=True)
        for k in ('audio','video','auto'):
            print(k, 'reported', sum(int(r[k]['passed']) for r in section),
                  'wrong', sum(int(r[k]['wrong']) for r in section),
                  'incorrect indices', [r['index'] for r in section if r[k]['wrong']], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--count', type=int, default=24)
    p.add_argument('--seed', type=int, default=82143912)
    p.add_argument('--source', choices=instrument.EUROPE, default='nordic')
    p.add_argument('--search', choices=instrument.EUROPE, default='gb')
    p.add_argument('--lengths', nargs='+', type=int, default=[20,30,45,60,90,120,180])
    p.add_argument('--workers', type=int, default=3)
    run(**vars(p.parse_args()))
