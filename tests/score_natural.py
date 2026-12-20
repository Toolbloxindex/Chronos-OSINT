"""Score immutable predictions after blind search. Optionally rerun negatives.

No dates are sent to the primary prediction process. Primary accuracy is
month AND region, based on the author's or collecting device's label.
A point in the same month is weak evidence, especially with few recordings.
"""
from pathlib import Path
from datetime import datetime, timezone, timedelta
from time import monotonic
import argparse
import csv
import json
import re
from collections import defaultdict

import numpy as np
import bank
import natural

UTC = timezone.utc

# Attribution details and recording context are kept with the web sources.
COMMONS = {
    '15979796': ('de', '2011-07-30', 'iPhone 4', 'Fairground'),
    '76711861': ('de', '2019-02-19', 'iPhone 8', 'Planetarium, edited'),
    '190616919': ('de', '2023-09-03', 'iPhone 5s', 'Railway station'),
    '194993217': ('de', '2026-06-20', 'iPhone 13', 'Pyrkon hall, 480p and muted'),
    '190787781': ('nordic', '2026-04-30', 'iPhone 13', 'Gulls, muted'),
    '191311796': ('nordic', '2026-05-02', 'iPhone 13', 'SweArena 26'),
    '191115301': ('nordic', '2026-05-02', 'iPhone 13', 'SweArena 19b'),
    '191307453': ('nordic', '2026-05-02', 'iPhone 13', 'SweArena 25'),
    '191113233': ('nordic', '2026-05-02', 'iPhone 13', 'SweArena 13')
}


def label(row):
    key, group = row['id'], row['group']
    ancillary = None
    if group == 'commons':
        region, day, device, note = COMMONS[key]
        source = 'Author date'
    elif group == 'everyday':
        items = json.loads(Path(__file__).with_name('everyday.json').read_text())
        r = items[key]
        region,day,device,note = 'de',r['date'],r['device'],r['note']
        source = 'Author date, Commons device category, '+r['stratum']+' group'
    elif group == 'aporee':
        items = json.loads(Path(__file__).with_name('aporee.json').read_text())
        r = items[key]
        region,day,device,note = r['grid'],r['date'],r['device'],r['note']
        source = 'radio aporee recording date and device description, '+r['stratum']
    elif group in ('vision','visiondev','visionextra'):
        from fetch_vision import MODELS, DEVICES_DEV
        folder = 'vision' if group == 'vision' else 'vision-dev'
        with (natural.CACHE/folder/(key+'.csv')).open(encoding='utf-8-sig',errors='replace') as f:
            obs = next(v for v in csv.DictReader(f) if 'still_0001' in v['File Name'])
        when = datetime.strptime(obs['Create Date'], '%Y:%m:%d %H:%M:%S')
        device = (MODELS if group=='vision' else DEVICES_DEV)[key][0].replace('_', ' ')
        region, day, note = 'de', when.date().isoformat(), 'VISION '+key
        source = 'Device creation field, timezone uncertain'
        ancillary = when.replace(tzinfo=UTC)
    elif group in ('motiondev','handheld','outdoor'):
        path = natural.CACHE/'advio'/(key+'.json')
        tag = json.loads(path.read_text())['movie_creation_utc']
        ancillary = datetime.fromisoformat(tag).astimezone(UTC)
        region, day, device = 'nordic', ancillary.date().isoformat(), 'iPhone'
        n = int(key[1:])
        scene = 'Mall' if n<=10 else 'Metro' if n<=12 else 'Office' if n<=19 else 'Outdoor'
        note = 'ADVIO '+key+' · '+scene
        source = 'Movie creation field, start time uncertain'
    elif group in ('vigo', 'pilot'):
        raw = '20190508_200450' if group == 'pilot' else re.search(r'\d{8}_\d{6}',key).group()
        when = datetime.strptime(raw, '%Y%m%d_%H%M%S').replace(tzinfo=timezone(timedelta(hours=2)))
        region, day = 'de', when.date().isoformat()
        device, note = 'Research camera', 'Spain, pilot' if group == 'pilot' else 'Spain, '+key[:4]
        source = 'Camera filename, estimated CEST'
        ancillary = when.astimezone(UTC)
    elif group == 'boots':
        region, day, device, note = 'gb', '2021-11-04', 'Galaxy S8', 'Nottingham library'
        source = 'Software test, approximate'
        ancillary = datetime.fromisoformat('2021-11-04T13:35:33+00:00')
    else:
        raise ValueError('Unknown cohort.')
    return dict(region=region, day=day, month=day[:7], device=device, note=note,
                source=source, nominal_utc=ancillary.isoformat() if ancillary else None)


def assess(row, truth):
    utc = row.get('raw_utc')
    moment = datetime.fromisoformat(utc) if utc else None
    region_ok = row.get('grid') == truth['region']
    month_ok = bool(moment and region_ok and utc[:7] == truth['month'])
    within_day = bool(moment and region_ok and abs((moment.date()-datetime.fromisoformat(truth['day']).date()).days) <= 1)
    delta = (moment-datetime.fromisoformat(truth['nominal_utc'])).total_seconds() if moment and truth['nominal_utc'] else None
    return dict(raw_utc=utc, grid=row.get('grid'), raw_month=month_ok, within_one_date=within_day,
                reported=row['reported'], month_agrees=bool(month_ok and row['reported']),
                month_disagrees=bool(not month_ok and row['reported']),
                nominal_delta_seconds=delta, channel=row.get('channel'), reasons=row['reasons'])


def day_coverage(root, info):
    t = bank.parse_day(info['day'])
    valid = sparse = 0
    for b in bank.blocks(info['region'], root, t, t+86400):
        x = b.load()
        z = x[t-b.start:t-b.start+86400]
        valid += int(((z>=-500)&(z<=500)).sum())
        sparse += sum(len(v) for _,v in bank.four_second_runs(z))
    return dict(day_readings=valid, four_second_readings=sparse)


def score(records, root):
    rows = []
    coverage = {}
    for trial in records:
        truth = label(trial)
        if trial['id'] not in coverage:
            coverage[trial['id']] = day_coverage(root, truth)
        key = {k:trial[k] for k in ('group','id','requested','primary','audio_seconds','video_seconds')}
        score = dict(**key, label=truth, coverage=coverage[trial['id']])
        for region in ('eu', truth['region']):
            score['eu' if region=='eu' else 'known'] = {
                k:assess(obs,truth) for k,obs in trial['predictions'][region].items()}
        rows.append(score)
    return rows


def recheck(rows, workers, root):
    t = monotonic()
    groups = defaultdict(list)
    for row in rows:
        if row['primary']:
            groups[row['label']['month']].append(row)
    for month, cohort in sorted(groups.items()):
        paths = {p.stem:p for p in natural.files(cohort[0]['group'])}
        windows = [natural.observations(paths[item['id']], item['requested']) for item in cohort]
        masked = natural.search(windows, workers, omit=month, root=root)
        for row, pred in zip(cohort, masked, strict=True):
            info = pred['predictions']
            for title,region in [('excluded_eu','eu'), ('excluded_known',row['label']['region'])]:
                for q in info[region].values():
                    if q.get('raw_utc', '')[:7] == month:
                        raise ValueError('The excluded month survived the mask.')
                row[title] = info[region]
        print('Re-scanned', len(cohort), 'without', month, round(monotonic()-t,1), flush=True)


def run(source, output, controls=False, workers=3, root=bank.DEFAULT):
    records = json.loads(source.read_text())
    group = records[0]['group']
    if any(v['group'] != group for v in records):
        raise ValueError('Use one file per group.')
    if sum(r['primary'] for r in records)!=natural.COUNTS[group]:
        raise ValueError('Some primary predictions are missing.')
    rows = score(records, root)
    if controls:
        recheck(rows, workers, root)
    natural.write(output, rows)
    primary = [r for r in rows if r['primary']]
    for region in ('eu','known'):
        for mode in natural.MODES:
            obs = [r[region][mode] for r in primary]
            n = sum(o['month_agrees'] for o in obs)
            wrong = sum(o['month_disagrees'] for o in obs)
            false = sum(r['excluded_'+region][mode]['reported'] for r in primary) if controls else None
            print(group, region, mode, f'{n}/{len(obs)} month agreed, {wrong} disagreed, {false} excluded false')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--controls', action='store_true')
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--root', type=Path, default=bank.DEFAULT)
    run(**vars(p.parse_args()))
