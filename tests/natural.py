"""Blind European media trial. Only sample arrays reach the lookup.

Primary runs predict for all Europe and for EACH individual grid, without
opening the label table. See score_natural.py for metadata comparisons and
the subsequent leave-month-out audit. This script never imports that table.
"""
from pathlib import Path
import argparse
import json
from time import monotonic
from unittest.mock import patch

import numpy as np

import bank
import capture
import instrument
import retrieve
import verdict

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'research'
GROUPS = ('commons', 'vision', 'vigo', 'pilot', 'boots', 'visiondev', 'motiondev',
          'handheld', 'outdoor', 'everyday', 'visionextra', 'aporee')
MODES = ('audio', 'video', 'auto')
COUNTS = dict(vision=8, commons=9, vigo=7, pilot=1, boots=1,
              visiondev=3, visionextra=3, motiondev=5, handheld=14, outdoor=4, everyday=24,
              aporee=24)


def files(group):
    measurements = CACHE/'measurements'
    if group == 'commons':
        paths = [p for p in measurements.glob('*.npz') if p.stem.isdigit()]
    elif group in ('everyday','aporee'):
        paths = list((CACHE/group).glob('*.npz'))
    elif group == 'vision':
        paths = list((CACHE/group).glob('D??.npz'))
    elif group in ('visiondev','visionextra'):
        # Chosen before any measurement of the three additional validation phones.
        ids = ('D09','D22','D33') if group=='visiondev' else ('D11','D14','D17')
        paths = [CACHE/'vision-dev'/(k+'.npz') for k in ids]
    elif group in ('motiondev','handheld','outdoor'):
        from fetch_advio import DEVELOPMENT, INDOOR, OUTDOOR
        ids = {'motiondev': DEVELOPMENT, 'handheld': INDOOR, 'outdoor': OUTDOOR}[group]
        paths = [CACHE/'advio'/f'A{i:02}.npz' for i in ids]
    elif group == 'vigo':
        paths = list((CACHE/group).glob('MOV*.mp4.npz'))
    else:
        paths = [measurements/('boots.npz' if group == 'boots' else 'mov2.npz')]
    if len(paths) != COUNTS[group] or any(not p.is_file() for p in paths):
        raise FileNotFoundError(f'Prepare all {COUNTS[group]} {group} caches first.')
    return sorted(paths)


def observations(path, n):
    # Video timestamps are elapsed seconds in presentation order.
    with np.load(path, allow_pickle=False) as z:
        duration = float(z['duration'])
        if n is not None and duration+.25 < n:
            return
        limit = n or 180
        mic = frames = None
        if 'x' in z:
            rate = int(z['fs']) if 'fs' in z else 2400
            mic = z['x'][:rate*limit].copy()
            if rate != capture.FS:
                # The seven additional Spanish recordings have exact
                # digital silence on the stored 2400 Hz audio channel.
                if np.any(mic):
                    raise ValueError('Re-extract non-silent audio at 8 kHz.')
                mic = np.zeros((round(len(mic)*capture.FS/rate), mic.shape[1]), 'f')
        if 'a' in z:
            t = z['t']
            count = np.searchsorted(t, limit)
            frames = z['a'][:count].copy(), t[:count].copy()
    a = round(len(mic)/capture.FS, 4) if mic is not None else None
    v = round(float(frames[1][-1]+np.median(np.diff(frames[1]))), 4) if frames else None
    if max(a or 0, v or 0) < min(limit, duration)-.65:
        raise ValueError('Incomplete excerpt. Use the complete decode or an explicit shorter window.')
    readings, missing = instrument.measure(mic, frames)
    qs, av = verdict.queries({k:t for k,t in readings.items() if t.quality>=.23})
    diag = dict(duration=round(duration,4), audio_seconds=a, video_seconds=v,
                measurements={k:t.summary() for k,t in readings.items()},
                skipped=missing, correlation=av)
    return qs, diag


def snapshot(report):
    match = report['best']
    info = dict(reported=bool(report['accepted']), reasons=report['reasons'],
                agreement=bool(report['agreement']))
    if match is not None:
        p = match['plan']
        info.update(grid=match['grid'], raw_utc=instrument.stamp(match['start']),
                    channel=match['kind'], starts=int(match['count']),
                    seconds=int(p.trace.seconds), step_s=1/p.rate,
                    checks=instrument.compact(match, 0)['checks'])
    return info


def search(records, workers=3, omit=None, root=bank.DEFAULT):
    """IDs here are opaque ordinals. No labels enter a primary run.

    For a control remove an entire UTC month across all European grids before
    enumerating starts. No selected peak or runner-up survives from a
    previous run. A missing block breaks any cross-boundary overlap.
    """
    channels = {(i,k):q for i,(queries, _) in enumerate(records) for k,q in queries.items()}
    scans, coarse = {}, {}
    if omit:
        a = bank.parse_day(omit+'-01')
        date = bank.utc(a)
        b = a + bank.month_len(date.year, date.month)

    def inputs(*args):
        for block in bank.blocks(*args):
            if not omit or block.end<=a or block.start>=b:
                yield block

    with patch.object(retrieve, 'blocks', inputs):
        for grid in instrument.EUROPE:
            scans[grid] = retrieve.search_grid(channels, grid, root=root, workers=workers, sparse=coarse)
    for i, (queries, diag) in enumerate(records):
        full = {g:{k:tables[i,k] for k in queries} for g,tables in scans.items()}
        sparse = {k:coarse[i,k] for k in queries if (i,k) in coarse}
        predictions = {}
        for region in ('eu', *instrument.EUROPE):
            tab = full if region=='eu' else {region:full[region]}
            out = {}
            for mode in MODES:
                r = verdict.across_rates(tab, sparse if 'de' in tab else {},
                                         None if mode=='auto' else {mode})
                if not queries:
                    r['reasons'] = [verdict.WEAK]
                out[mode] = snapshot(r)
            predictions[region] = out
        yield dict(**diag, predictions=predictions)


def lengths(group):
    # Primary for handheld media = website default. The other camera
    # caches contain only 126 s, so use the same 120 s for the pilot.
    main = 120 if group in ('pilot','vigo') else None
    other = [15,30,45,60,90]
    if main is None:
        other.append(120)
    if group == 'boots':
        other += [240, 431]
    return [main, *other]


def write(dest, result):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(result, allow_nan=False, separators=(',',':')))
    tmp.replace(dest)


def run(group, output, workers=3, root=bank.DEFAULT):
    t0 = monotonic()
    paths = files(group)
    results = []
    for j, seconds in enumerate(lengths(group)):
        windows, keys = [], []
        for path in paths:
            pair = observations(path, seconds)
            if pair is not None:
                windows.append(pair)
                keys.append(path.stem)
        if not windows:
            continue
        forecasts = list(search(windows, workers, root=root))
        for key,row in zip(keys, forecasts, strict=True):
            results.append(dict(id=key, group=group, requested=seconds, primary=(j==0), **row))
        write(output, results)
        print(group, seconds or 'default', len(windows), 'complete', round(monotonic()-t0,1), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group', choices=GROUPS)
    parser.add_argument('output', type=Path)
    parser.add_argument('--root', type=Path, default=bank.DEFAULT)
    parser.add_argument('--workers', type=int, default=3)
    run(**vars(parser.parse_args()))
