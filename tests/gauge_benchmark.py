"""Numbered microphone tests across four 60 Hz regions, recorded in spring 2026.

Prepare with experiments/gauge.py --days --audio --assemble. The microphones
are published examples, selected by their author for good AND bad results.
They are development probes. No independent clock calibration is assumed.
"""
import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np

from archive import GRIDS
import instrument
import retrieve
import verdict
from bank import utc, parse_day

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE / 'research' / 'gauge'
AREAS = ('ei', 'tx', 'qc', 'we')
LENGTHS = (10, 15, 20, 30, 45, 60, 90, 120, 180, 240, 300)


def candidates(x, root):
    readings, skipped = instrument.measure(x=x, hz=60, mode='audio')
    if 'audio' not in readings:
        return {}, skipped, {}
    a = readings['audio']
    if a.quality < verdict.SEARCH_QUALITY:
        return {}, skipped, dict(a.summary(), quality=round(a.quality, 4), sigma=round(a.sigma, 4))
    tables = {k:retrieve.search_grid(readings, k, root) for k in AREAS}
    return tables, skipped, dict(a.summary(), quality=round(a.quality, 4), sigma=round(a.sigma, 4))


def decide(tables):
    if not tables:
        return {}
    v = verdict.evaluate(tables)
    b = v['best']
    if b is None:
        return {}
    return dict(instrument.compact(b, 0), research_grid_second=instrument.stamp(b['start']))


def exclude_day(tables, day):
    # Re-rank with the reference date excluded, including intervals that
    # cross either edge. A small retained short list can reduce alternatives.
    t = parse_day(day)
    return {k:{ch:table.filter(lambda starts: (starts+table.plan.trace.start+table.plan.trace.seconds<=t) |
                                            (starts+table.plan.trace.start>=t+86400))
                 for ch,table in channels.items()} for k,channels in tables.items()}


def label(index):
    # Separate scoring information only. Software times are from the
    # public comparison repository. Other local labels have day precision.
    return {1:('2026-04-20','16:36:05'), 2:('2026-04-20',None),
            3:('2026-04-23',None), 4:('2026-05-11',None),
            5:('2026-04-23','16:18:37'), 6:('2026-05-11',None)}[index]


def evaluate(index, folder=ROOT, lens=LENGTHS):
    with np.load(folder/f'probe-{index}.npz', allow_pickle=False) as data:
        x, fs = data['x'], int(data['fs'])
    duration = len(x)//fs
    for n in sorted(set(k for k in (*lens,duration) if k<=duration)):
        start = monotonic()
        tables, skipped, stats = candidates(x[:n*fs],folder/'archive')
        v = decide(tables)
        assert not any(t.plan.trace.kind!='audio' for r in tables.values() for t in r.values())
        elapsed = monotonic()-start
        day, when = label(index)
        c = decide(exclude_day(tables, day))
        r = v.get('checks', {})
        print('%s %3s' % (index,n), v.get('grid','--'), v.get('leading_start_utc','–'),
              '*' if v.get('passed') else '.', 'x' if c.get('passed') else '.',
              ' '.join(f'{r.get(k,0):.2f}' for k in ('correlation','changes','fit','separation','tail_gap')),
              stats.get('db'),stats.get('quality'),flush=True)
        yield dict(id=index, length=n, signal=stats, skipped=skipped, label_day=day, label_utc=when,
                   search=v, excluded=c, wall_seconds=round(elapsed,4))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--ids',type=int,nargs='+',default=list(range(1,7)))
    opt=parser.parse_args()
    for k in AREAS:
        GRIDS.setdefault(k,k)
    results = [v for i in opt.ids for v in evaluate(i)]
    opt.out.write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
