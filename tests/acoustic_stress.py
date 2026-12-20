"""Development only. Test the denoiser or edge selection on WHU 1–42.

Both variants use the same production acceptance thresholds. Durations and
offsets can overlap. A count of windows is never a count of independent
recordings. No sound from the later test days is used.
"""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import numpy as np
import acoustic
import hum
from microphones import readings, summary, references, GROUPS


def windows(panel):
    if panel == 'standard':
        for length in (30, 45, 60, 90):
            for offset in range(0, 251-length, length):
                yield length, offset
        yield 90, 153
    else:
        rng = np.random.default_rng(572924)
        for length in (28, 33, 37, 42, 48, 54, 59, 65, 72, 81, 87, 97, 100):
            yield length, int(rng.integers(1, 250-length))


def run(dest, panel, workers, captures=Path('research'), fade=False):
    paths = [captures/'whu8/H1'/f'{i:03}.npy' for i in range(1, 43)]
    gallery = list(references(captures/'whu', GROUPS[:19]))
    dest.parent.mkdir(parents=True, exist_ok=True)
    records = []
    start = monotonic()
    variants = ('selected', 'entire') if fade else ('residual', 'physical')
    for length, pos in windows(panel):
        if fade and length<44:
            continue
        for name in variants:
            switch = nullcontext()
            if name == 'physical':
                switch = patch.object(acoustic, 'denoise', return_value=None)
            if name == 'entire':
                switch = patch.object(hum,'stable_span',lambda q:(0,q.seconds))
            with switch:
                batch = readings(paths, length, pos, gallery, captures/'whu/truth.json', workers)
            counts = summary(batch)
            print(length, pos, name, round(monotonic()-start, 1),
                  *[counts[k] for k in ('raw5','report5','wrong5','excluded_false')], flush=True)
            for record in batch:
                record['estimator'] = name
            records.extend(batch)
        tmp = dest.with_suffix('.tmp')
        tmp.write_text(json.dumps(records, allow_nan=False, separators=(',', ':')))
        tmp.replace(dest)
    for name in variants:
        rows = [r for r in records if r['estimator'] == name]
        print(name, summary(rows), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dest', type=Path)
    p.add_argument('--panel', choices=('standard', 'shifted'), default='standard')
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--fade', action='store_true',help='Test short-clip edge selection.')
    run(**vars(p.parse_args()))
