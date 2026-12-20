"""Temporal convolution models for near-synchronous illumination.

The model sees only the motion of sixteen brightness bands. It produces
relative grid frequency, in mHz. Trained on simulations, not recordings.
No Torch, network access or GPU required for inference.
"""
from functools import lru_cache
import hashlib
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.special import expit

WEIGHTS = Path(__file__).resolve().parents[1] / 'models' / 'aperture.npz'
CHECKSUM = '7f5b70017a438b266c5b5f54348e296b4bc8d92b7ec0d52fc6697611060adb9d'
WIDE = WEIGHTS.with_name('bands.npz')
WIDE_CHECKSUM = 'dc4043f4b429b4b6ebf3caa8779d3bc01a1bd7736bfa53d3d2b0b2292da52131'


def blur(y, sigma, order=0):
    k = int(round(sigma*3))
    r = np.arange(-k, k+1, dtype=np.float32)
    g = np.exp(-.5 * (r/sigma)**2)
    g /= g.sum()
    if order:
        g = g*r*10/(sigma*sigma)
    return ndi.correlate1d(y, g, axis=0, mode='nearest')


def rms(x):
    return float(np.maximum(np.mean(x*x)**.5, 1.e-6))


def inputs(x):
    x = x - x.mean(0, keepdims=True)
    x -= x.mean(1, keepdims=True)
    y = blur(x, 1.3)
    v = blur(x, 1.9, 1)
    a, b = rms(y), rms(v)
    return np.concatenate((y/a, v/b, (y-blur(x, 7))/b*3, v/a), axis=1).clip(-5, 5)


def multiscale(x):
    x = x-x.mean(0, keepdims=True)
    total = x.mean(1, keepdims=True)
    x -= total
    y = blur(x, 1.)
    v = blur(x, 1.3, 1)
    s = blur(x, 3.8, 1)
    w = blur(x, 7.5)
    a, b = rms(y), rms(v)
    d = blur(total, 1.3, 1)
    g = np.repeat(np.c_[blur(total, 1.)/a, d/b], 8, axis=1)
    return np.concatenate((y/a, v/b, s/b, (y-w)*3/b, v/a, g), axis=1).clip(-5, 5)


@lru_cache(maxsize=2)
def weights(wide=False):
    path, checksum = (WIDE, WIDE_CHECKSUM) if wide else (WEIGHTS, CHECKSUM)
    if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
        raise ValueError('The flicker model failed its integrity check.')
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def conv(z, d, key, dilation=1):
    w, bias = d[key+'.weight'], d[key+'.bias']
    if w.shape[-1] == 1:
        return (z @ w[:, :, 0].T) + bias
    c = z @ w[:, :, 1].T + bias
    if len(z) > dilation:
        c[dilation:] += z[:-dilation] @ w[:, :, 0].T
        c[:-dilation] += z[dilation:] @ w[:, :, 2].T
    return c


def infer(features, wide=False):
    d = weights(wide)
    x = conv(features, d, 'entry')
    for i, rate in enumerate(d['dilations']):
        y = conv(x, d, f'units.{i}.a', int(rate))
        x += .5 * conv(y * expit(y), d, f'units.{i}.b')
    coef = blur(conv(x, d, 'exit'), 2.0 if wide else 2.7)
    return np.mean(coef * features[:, 16:48 if wide else 32], axis=1)


def estimate(rows, t, times, log=False, wide=False):
    """rows is frames × 64 with luma on the range 0–255."""
    fps = (len(t)-1)/(t[-1]-t[0])
    x = rows.reshape(len(t), 16, -1).mean(2)
    if log:
        x = np.log(np.maximum(x, 10))
    x = ndi.gaussian_filter1d(x, (.06 if wide else .04)*fps, axis=0)
    data = np.stack([np.interp(times, t, b) for b in x.T], axis=1)
    # The simulation uses 0.020 Hz as its unit.
    features = multiscale if wide else inputs
    return infer(features(data.astype('f')), wide).astype(float) * 20
