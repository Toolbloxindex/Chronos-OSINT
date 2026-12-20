"""ENF-WHU microphone challenge. No calendar time is provided by this release.

Search complete day records, before reading the day-file identity or voltage
alignment. Each day is on a separate numerical axis, never concatenated
across a recording gap. An excluded-day control remerges all other days'
independent candidate lists. The negative files have no correct answer.
"""
from pathlib import Path
import argparse
import json
from time import monotonic

import numpy as np
from scipy import ndimage as ndi

from bank import bounded_map
from capture import FS
from fetch_whu import GROUPS
from whu_truth import frequency
from instrument import measure
import retrieve
import verdict

SPACING = 150_000
LENGTHS = (15, 30, 45, 60, 90, 120, 180, 240)


def references(root, days):
    for index, tag in enumerate(days):
        v, missing = frequency(root/'H1_ref_one_day'/f'{tag}_ref.npy')
        if len(v) >= SPACING*10:
            raise ValueError('Day exceeds the independent time axis.')
        # Use the same one-second frequency samples for every query.
        # Exclude a sample if its smoothing kernel includes an invalid
        # phasor. The first phasor alone has no instantaneous frequency.
        missing[0] = True
        smoothed = ndi.gaussian_filter1d(v, 3.)[5::10].astype('f')
        mask = ndi.maximum_filter1d(missing, size=25)[5::10]
        smoothed[mask] = 0.
        bad = np.zeros(len(smoothed)+1, 'i')
        np.cumsum(mask, out=bad[1:])
        yield index*SPACING, smoothed, bad


def extract(path, seconds, offset=0):
    data = np.load(path, allow_pickle=False, mmap_mode='r')
    pcm = data[offset*FS:(offset+seconds)*FS]
    if len(pcm) != seconds*FS or pcm.dtype != np.int16:
        raise ValueError('Missing microphone samples.')
    obs, skipped = measure(x=pcm.astype('f')/32768)
    q = obs.get('audio')
    return (q if q and q.quality >= .23 else None,
            q.summary() if q else skipped)


def merge(parts, omitted=None):
    combined = None
    for j, t in enumerate(parts):
        if j == omitted:
            continue
        if combined is None:
            combined = retrieve.Table.empty(t.plan)
        combined.merge(t)
    return verdict.evaluate({'whu': {'audio': combined}}) if combined is not None else verdict.evaluate({})


def search(traces, gallery, workers):
    plans = {i: retrieve.plan(q) for i, q in enumerate(traces) if q is not None}
    def query(item):
        t, v, bad = item
        # This research archive contains measured float-valued frequencies.
        # The production monthly archives use int16 mHz instead.
        cache = {}
        tables = {}
        for j, p in plans.items():
            if p.sigma not in cache:
                cache[p.sigma] = np.correlate(v, retrieve.fir(p.sigma), 'same')
            left = cache[p.sigma]
            tables[j] = retrieve.search_prepared(t, left, bad, 0, p, k=28, raw=v)
        return tables
    parts = [[] for _ in traces]
    if plans:
        for record in bounded_map(query, gallery, workers):
            for i, table in record.items():
                parts[i].append(table)
    return parts


def decisions(rows):
    return [merge(row) for row in rows]


def score(report, target=None):
    b = report['best']
    row = dict(passed=bool(report['accepted']), reasons=report['reasons'],
               correct_day=False, within5=False, within10=False)
    if b:
        d = int(b['start']//SPACING)
        start = b['start'] - d*SPACING
        row.update(leading_day=GROUPS[d], start=round(float(start), 2),
                   eligible=int(b['count']), gap=round(b['stats']['separation'], 4))
        if target and target['index']==d:
            delta = float(start-target['seconds'])
            row.update(correct_day=True, offset_error=round(delta, 2),
                       within5=abs(delta)<=5, within10=abs(delta)<=10)
    return row


def readings(paths, n, offset, gallery, truth_file, workers):
    # The lookup takes no names, civil dates, device tags or day labels.
    signals = list(bounded_map(lambda p: extract(p, n, offset), paths, workers))
    parts = search([q for q, _ in signals], gallery, workers)
    reports = list(bounded_map(merge, parts, workers))
    # Score frozen full-gallery answers first. Only the negative control
    # sees the target day index, to remove that entire day from the bank.
    truth = json.loads(truth_file.read_text())
    out = []
    for path, (_, diag), tables, result in zip(paths, signals, parts, reports):
        row = dict(record=path.stem, length=n, offset=offset, diagnostic=diag)
        if path.parent.name == 'H0':
            row.update(negative=True, full=score(result))
        else:
            target = truth[str(int(path.stem))].copy()
            target['seconds'] += offset
            row.update(negative=False, reference=target['group'],
                       expected_second=round(target['seconds'], 2), full=score(result, target))
            excluded = merge(tables, target['index'])
            row.update(excluded=score(excluded))
        out.append(row)
    return out


def summary(data):
    pos = [r['full'] for r in data if not r['negative']]
    ctrl = [r['excluded'] for r in data if not r['negative']]
    neg = [r['full'] for r in data if r['negative']]
    return dict(n=len(pos), raw5=sum(m['within5'] for m in pos),
                report5=sum(m['within5'] and m['passed'] for m in pos),
                report10=sum(m['within10'] and m['passed'] for m in pos),
                day=sum(m['correct_day'] and m['passed'] for m in pos),
                wrong5=sum(m['passed'] and not m['within5'] for m in pos),
                declined=sum(not m['passed'] for m in pos),
                excluded_false=sum(m['passed'] for m in ctrl),
                no_hum=len(neg), no_hum_false=sum(m['passed'] for m in neg))


def run(output, cohort, lengths, workers, offset=0, captures=Path('research')):
    test = cohort=='test'
    ids = range(43,131) if test else range(1,43)
    paths = [captures/'whu8/H1'/f'{i:03}.npy' for i in ids]
    if test:
        paths.extend(captures/'whu8/H0'/f'O{i:02}.npy' for i in range(1,11))
    gallery = list(references(captures/'whu', GROUPS if test else GROUPS[:19]))
    print('Gallery', len(gallery), 'days.', sum(len(v) for _,v,_ in gallery),'seconds.')
    output.parent.mkdir(parents=True, exist_ok=True)
    t0 = monotonic()
    report = []
    for n in lengths:
        if n+offset>250:
            raise ValueError('Excerpt exceeds the original-rate local cache.')
        batch = readings(paths, n, offset, gallery, captures/'whu/truth.json', workers)
        report.extend(batch)
        tmp = output.with_suffix('.tmp')
        tmp.write_text(json.dumps(report, separators=(',', ':'), allow_nan=False))
        tmp.replace(output)
        print(n, round(monotonic()-t0, 1), summary(batch), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--cohort', choices=('dev','test'), default='dev')
    p.add_argument('--offset', type=int, default=0)
    p.add_argument('--lengths', nargs='+', type=int, default=LENGTHS)
    p.add_argument('--workers', type=int, default=3)
    run(**vars(p.parse_args()))
