"""Cache indoor smartphone observations from the public VISION dataset.

CSP Lab, University of Florence, 2017. CC BY-SA 4.0.
Shullani et al., https://doi.org/10.1186/s13635-017-0067-2
Use only the first unedited indoor/still take for each listed device.
The compact cache is local. No video or extracted frames are redistributed.
"""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import time

import numpy as np
from capture import decode, describe, FS

URL = 'https://lesc.dinfo.unifi.it/VISION'
MODELS = {
    'D01': ('Samsung_GalaxyS3Mini', 'mp4'),
    'D02': ('Apple_iPhone4s', 'mov'),
    'D03': ('Huawei_P9', 'mp4'),
    'D04': ('LG_D290', 'mp4'),
    'D06': ('Apple_iPhone6', 'mov'),
    'D07': ('Lenovo_P70A', '3gp'),
    'D23': ('Asus_Zenfone2Laser', 'mp4'),
    'D29': ('Apple_iPhone5', 'mov')
}
# Exploratory recordings are from separate phones and calendar days.
# The original evaluation cohort remains fixed at eight.
DEVICES_DEV = {
    'D09': ('Apple_iPhone4', 'mov'),
    'D22': ('Samsung_GalaxyTrendPlus', 'mp4'),
    'D33': ('Huawei_Ascend', 'mp4'),
    'D11': ('Samsung_GalaxyS3', 'mp4'),
    'D14': ('Apple_iPhone5c', 'mov'),
    'D17': ('Microsoft_Lumia640LTE', 'mp4')
}
MAX = 260_000_000


def sources(key):
    device, ext = (MODELS if key in MODELS else DEVICES_DEV)[key]
    folder = f'{key}_{device}'
    name = f'{key}_V_indoor_still_0001.{ext}'
    return (f'{URL}/dataset/{folder}/videos/indoor/{name}',
            f'{URL}/statistics/VISION_stats/exifStatsAll/{folder}/summary/{key}_V_indoor.csv')


def transfer(url, path, limit=MAX):
    # The source is intentionally slow. Use one sequential transfer at a
    # time, honor Retry-After, and resume any interrupted large file.
    for attempt in range(4):
        if shutil.disk_usage(path.parent).free < MAX+2_600_000_000:
            raise OSError('Not enough disk space for the next download.')
        cmd = ['curl', '-fsSL', '--proto', '=https', '--max-time', '10800',
               '--speed-limit', '1500', '--speed-time', '180', '--max-filesize', str(limit),
               '--dump-header', '-', '--output', str(path)]
        if path.exists() and path.stat().st_size:
            cmd += ['--continue-at', '-']
        p = subprocess.run([*cmd, url], stdout=subprocess.PIPE, timeout=11000)
        if p.returncode == 0:
            return
        text = p.stdout.decode(errors='replace').lower()
        if ' 404 ' in text:
            raise OSError('File no longer available.')
        retry = next((s.split(':', 1)[1].strip() for s in text.splitlines()
                      if s.startswith('retry-after:')), '')
        wait = max(600 if ' 429 ' in text else 90, int(retry) if retry.isdecimal() else 0)
        if attempt < 3:
            print('Transfer interrupted, retry in', wait, 'seconds.', flush=True)
            time.sleep(wait)
    raise OSError('Transfer did not complete.')


def save_cache(key, source, dest):
    streams, duration = describe(source)
    if not 50 <= duration <= 90 or 'video' not in streams:
        raise ValueError(f'Unexpected source duration for {key}.')
    a, t = decode(source, streams['video'], 0, 90)
    if len(t) == 0 or t[-1] < duration-.75:
        raise ValueError(f'Missing frames for {key}.')
    sound = {}
    if 'audio' in streams:
        x = decode(source, streams['audio'], 0, 90)
        if len(x)/FS < duration-.8:
            raise ValueError(f'Missing sound for {key}.')
        sound = {'x': x}
    with source.open('rb') as raw:
        digest = hashlib.file_digest(raw, 'sha256').hexdigest()
    info = dict(key=key, source=sources(key)[0], sha256=digest, bytes=source.stat().st_size,
                seconds=duration, frames=len(t), date_fetched=datetime.now(timezone.utc).isoformat())
    tmp = dest.with_suffix('.tmp')
    with tmp.open('wb') as out:
        np.savez(out, a=a, t=t, duration=duration, fs=FS, **sound)
    with np.load(tmp, allow_pickle=False) as test:
        assert np.array_equal(test['t'], t) and np.array_equal(test['a'], a)
        if sound:
            assert np.array_equal(test['x'], x)
    tmp.replace(dest)
    dest.with_suffix('.json').write_text(json.dumps(info, indent=2))
    print(key, len(t), 'frames,', round(duration, 2), 'seconds, source', digest, flush=True)


def collect(key, folder, tmp):
    dest = folder/f'{key}.npz'
    csv = folder/f'{key}.csv'
    url, statistics = sources(key)
    if not dest.exists():
        path = tmp/(key+'.part')
        transfer(url, path)
        save_cache(key, path, dest)
        path.unlink()
    if not csv.exists():
        time.sleep(5)
        transfer(statistics, csv, 250000)


def run(keys, folder):
    cache = folder/'transfer'
    cache.mkdir(parents=True, exist_ok=True)
    for i, key in enumerate(keys):
        if i:
            time.sleep(10)
        print('Preparing', key, flush=True)
        collect(key, folder, cache)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('keys', nargs='*')
    p.add_argument('--dev', action='store_true')
    p.add_argument('--folder', type=Path)
    args = p.parse_args()
    cohort = DEVICES_DEV if args.dev else MODELS
    if any(key not in cohort for key in args.keys):
        p.error('Choose devices within the same cohort.')
    folder = args.folder or Path('research/vision-dev' if args.dev else 'research/vision')
    run(args.keys or list(cohort), folder)
