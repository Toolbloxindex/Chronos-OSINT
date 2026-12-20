"""Deterministic camera controls. Simulated tiles are not real video evidence.

Generate observations in exactly the geometry delivered by the media decoder.
The recording clock drifts independently from a measured one-second grid. The
test passes only the resulting brightness array and relative frame timestamps
to the estimator. This does not model every phone's denoiser or exposure control.
"""
from pathlib import Path
import argparse
import json
from time import monotonic

import numpy as np
from scipy import ndimage as ndi

from controls import sample
import light
import retrieve
import verdict
from traces import WeakSignal

SHAPES = ('steady', 'drift', 'pan', 'unlit')


def camera(y, rng, fps, profile='steady', carrier=100, axis=0, measured=None):
    """Rolling shutter, per-frame quantization, local light mixture and panning."""
    dynamic = profile in ('drift', 'pan')
    n = len(y)
    shape = (64, 32) if axis == 0 else (32, 64)
    h, w = shape
    bias = float(rng.normal(0, 27))  # parts per million in the sensor clock
    phase = rng.uniform(-np.pi, np.pi)
    light_fraction = {'steady': .07, 'drift': .037, 'pan': .026, 'unlit': 0.}[profile]
    light_fraction *= rng.uniform(.7, 1.4)
    readout = rng.uniform(.28, .96)/fps
    clock = np.arange(round(n*fps))/fps
    if profile == 'pan':
        keep = rng.random(len(clock)) > .013
        keep[[0, -1]] = True
        clock = clock[keep]
    t = np.round(clock*600)/600  # timestamp quantization
    sensor = clock*(1.+bias*1.e-6)+rng.normal(0, .000013 if dynamic else .000002, len(t))
    offset = rng.uniform(-.45, .45)
    # Integrate at 100 Hz with a subsecond starting phase.
    u = np.arange(-100, 100*n+101)*.01
    samples = (np.arange(n)+.5,y) if measured is None else measured
    f = np.interp(u+offset,*samples)
    c = (np.cumsum(f)-.5*f)*1.e-5
    rr = (np.arange(h)+.5)/h
    angles = 2*np.pi*(carrier*sensor[:, None]+2*np.interp(sensor, u, c)[:, None]+
                      carrier*readout*rr[None, :])+phase
    # Fixed world texture with a spatially varying mix of two lamp phases.
    def density():
        v = ndi.gaussian_filter(rng.normal(size=(h+48, w+48)), rng.uniform(1., 5.))
        return v/v.std()
    bg = (138+23*density()+6*density()).clip(22, 234)
    mix = np.clip(.55+.16*density(), 0, 1)
    lamp = bg*light_fraction*(mix+(1-mix)*np.exp(1j*rng.uniform(.25, 1.6)))
    amp = {'steady': .012, 'drift': 1.8, 'pan': 8., 'unlit': 5.}[profile]
    steps = rng.normal(size=(2, n*3+2))
    directions = np.array([np.interp(clock*3, np.arange(len(a)), a) for a in steps])
    directions = np.clip(amp*ndi.gaussian_filter1d(directions, fps*.16, axis=1), -22., 22.)
    frames = np.empty((len(t), h, w), dtype='uint16')
    stride = 128
    for start in range(0, len(t), stride):
        cut = slice(start, start+stride)
        dy, dx = directions[:, cut]
        i, j = np.indices(shape)
        coords = np.array([i[None]+24+dy[:, None, None], j[None]+24+dx[:, None, None]])
        def move(x):
            return ndi.map_coordinates(x, coords, order=1, mode='nearest', prefilter=False)
        pixels = move(bg)+(move(lamp)*np.exp(1j*angles[cut, :, None])).real
        pixels += rng.normal(0, .31 if dynamic else .14, size=pixels.shape)
        frames[cut] = np.rint(pixels*256).clip(0, 65535)
    if axis:
        frames = frames.transpose(0, 2, 1).copy()
    return frames, t, dict(profile=profile, fps=fps, axis=axis, clock_ppm=bias, offset=offset,
                           readout_s=readout, light_fraction=light_fraction)


def make(grid, seed, n, reps, profiles, rates):
    rng = np.random.default_rng(seed+n*1000)
    for i in range(reps):
        y, expected = sample(grid, rng, n)
        for k, shape in enumerate(profiles):
            a, t, meta = camera(y, rng, rates[i % len(rates)], shape, axis=int(i % 5 == 4))
            try:
                trace = light.estimate(a, t)
            except WeakSignal:
                trace = None
            yield trace, dict(y=expected, grid=grid, seconds=n, index=i, **meta)


def run(output, count, seed, source, search, profiles, rates, lengths):
    rows = []
    start = monotonic()
    for n in lengths:
        records = list(make(source, seed, n, count, profiles, rates))
        active = {i: q for i, (q, _) in enumerate(records) if q and q.quality >= .23}
        full = retrieve.search_grid(active, search, workers=3) if active else {}
        for i, (q, info) in enumerate(records):
            row = dict(info, search=search, passed=False, correct=False, wrong=False)
            if i in full:
                a = verdict.evaluate({search: {'video': full[i]}})
                b = a['best']
                if b:
                    good = row['profile'] != 'unlit' and source == search and abs(b['start']-row['y']) <= 5
                    row.update(passed=bool(a['accepted']), correct=bool(good),
                               wrong=bool(a['accepted'] and not good), reasons=a['reasons'],
                               error=round(b['start']-row['y'], 2), diagnostic=q.summary())
            rows.append(row)
        output.parent.mkdir(exist_ok=True, parents=True)
        tmp = output.with_suffix('.tmp')
        tmp.write_text(json.dumps(rows, separators=(',', ':'), allow_nan=False))
        tmp.replace(output)
        for shape in profiles:
            part = [r for r in rows if r['seconds'] == n and r['profile'] == shape]
            print(n, shape, len(part), 'raw', sum(r['correct'] for r in part),
                  'reported', sum(r['passed'] for r in part), 'wrong', sum(r['wrong'] for r in part),
                  'elapsed', round(monotonic()-start, 1), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--count', type=int, default=8)
    p.add_argument('--seed', type=int, default=983725)
    p.add_argument('--source', choices=['de', 'gb', 'nordic','ie'], default='gb')
    p.add_argument('--search', choices=['de', 'gb', 'nordic','ie'], default='gb')
    p.add_argument('--profiles', nargs='+', choices=SHAPES, default=SHAPES)
    p.add_argument('--rates', nargs='+', type=float, default=[30., 60.])
    p.add_argument('--lengths', nargs='+', type=int, default=[15, 20, 30, 45, 60, 90])
    run(**vars(p.parse_args()))
