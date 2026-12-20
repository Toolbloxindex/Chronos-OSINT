"""Ablation study of the five-day Korean gallery using original public media.

Use collect.py kr and app/bank.py --kr first. Each duration uses consecutive
non-overlapping windows after a 2 second lead-in. Windows of different
durations overlap. Only the scorer reads the recording timestamp. Local
filename labels are study times, not independently calibrated clocks.
"""
from pathlib import Path
import argparse
from datetime import datetime, timezone
import json
from time import monotonic

import numpy as np

from bank import blocks, bounded_map, utc
from capture import FS
from instrument import measure
import retrieve
import verdict

MIC = 'audio'
CAM = 'video'
AUX = 'both'
MODES = (MIC, CAM, 'auto')
KR = 'kr'
DEFAULT_LENGTHS = (8, 10, 12, 15, 20, 30, 45, 60, 120)


def clips(folder, seconds, cohort, start):
    for path in sorted(folder.glob('*202109*.npz')):
        phone = path.name.startswith(('iphone', 'zflip'))
        if cohort != 'all' and phone != (cohort == 'phones'):
            continue
        with np.load(path, allow_pickle=False) as data:
            assert int(data['fs']) == FS
            a, t, x = data['a'], data['t'], data['x']
        for pos in range(start, 123-seconds, seconds):
            take = (t >= pos) & (t < pos+seconds)
            mic = x[FS*pos:FS*(pos+seconds)]
            yield (path.name, pos), (mic, (a[take], t[take]-pos))


def prepare(payload):
    mic, frame = payload
    readings, failures = measure(mic, frame, 60)
    accepted = {k: v for k, v in readings.items() if v.quality >= .23}
    qs, av = verdict.queries(accepted)
    return qs, av, {k: v.summary() for k, v in readings.items()}, failures


def target(label):
    name, pos = label
    civil = datetime.strptime(name.split('.')[0].split('_', 1)[1], '%Y%m%d_%H%M%S')
    epoch = civil.replace(tzinfo=timezone.utc).timestamp()-9*3600+pos
    return epoch


def search_days(queries, threads=3):
    plans = {k: retrieve.plan(q, True) for k, q in queries.items()}

    def one(block):
        values = block.load()
        return block.start, retrieve.lookup_block((block.start, values, 0, 10), plans)

    days = dict(bounded_map(one, list(blocks(KR)), threads))
    if len(days) != 5:
        raise RuntimeError('Install the five study days before running this test.')
    return days


def merge(days, key, kinds, omit=None):
    """Build a genuine excluded-day gallery, including fresh runners-up."""
    table = {}
    for start, chunks in days.items():
        if start == omit:
            continue
        for kind in kinds:
            t = chunks[key, kind]
            if kind not in table:
                table[kind] = retrieve.Table.empty(t.plan)
            table[kind].merge(t)
    return {KR: table}


def rating(report, truth, masked=False):
    a = report['best']
    error = round(float(a['start']-truth), 2) if a else None
    return dict(passed=bool(report['accepted']), reasons=report['reasons'],
                error_s=error, within_5s=bool(not masked and a and abs(error) <= 5),
                agreement=report['agreement'], channel=a['kind'] if a else None,
                starts=int(a['count']) if a else 0,
                checks={k: round(float(a['stats'][k]), 5) for k in
                        ('separation', 'tail_gap', 'correlation', 'changes', 'fit', 'gain', 'bias', 'top')}
                if a else {})


def run_length(folder, seconds, cohort='all', start=2, workers=3):
    labels, measured = [], []
    for label, payload in clips(folder, seconds, cohort, start):
        labels.append(label)
        measured.append(prepare(payload))
    numeric = {(i, k): trace for i, (q, _, _, _) in enumerate(measured) for k, trace in q.items()}
    days = search_days(numeric, workers)
    results = []
    for i, (qs, av, diag, missed) in enumerate(measured):
        full = merge(days, i, qs)
        # Freeze the decision on the full gallery *before* scoring.
        reports = {m: verdict.evaluate(full, None if m == 'auto' else {m}) for m in MODES}
        label = labels[i]
        t0 = target(label)
        withheld = next(d for d in days if d <= t0 < d+86400)
        control = merge(days, i, qs, omit=withheld)
        row = dict(file=label[0].removesuffix('.npz'), offset=label[1], length=seconds,
                   expected_utc=utc(t0).isoformat(), diagnostics=diag, missed=missed,
                   full={k: rating(v, t0) for k, v in reports.items()},
                   excluded_day={m: rating(verdict.evaluate(control, None if m == 'auto' else {m}), t0, True)
                                 for m in MODES})
        results.append(row)
    return results


def count(rows, mode):
    pos = [r['full'][mode] for r in rows]
    return dict(n=len(pos), top=sum(m['within_5s'] for m in pos),
                correct=sum(m['within_5s'] and m['passed'] for m in pos),
                wrong=sum(m['passed'] and not m['within_5s'] for m in pos),
                declined=sum(not m['passed'] for m in pos),
                excluded_false=sum(r['excluded_day'][mode]['passed'] for r in rows))


def store(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(rows, separators=(',', ':'), allow_nan=False))
    tmp.replace(path)


def run(output, folder, lengths, cohort, start, workers):
    begin = monotonic()
    out = []
    for sec in lengths:
        part = run_length(folder, sec, cohort, start, workers)
        out.extend(part)
        store(output, out)
        print(sec, f'{monotonic()-begin:.1f}s', *[f'{m} {list(count(part,m).values())}' for m in MODES], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--folder', type=Path, default=Path('research/measurements'))
    p.add_argument('--lengths', type=int, nargs='+', default=DEFAULT_LENGTHS)
    p.add_argument('--cohort', choices=('phones', 'other', 'all'), default='all')
    p.add_argument('--start', type=int, default=2)
    p.add_argument('--workers', type=int, default=3)
    print('Columns are count, top within 5s, correct reported, wrong reported, declined, false on excluded day.')
    run(**vars(p.parse_args()))
