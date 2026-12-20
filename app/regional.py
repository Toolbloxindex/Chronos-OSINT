"""Cross-station phase matching for a short list of optical candidates.

These covariance profiles describe simultaneous frequency changes at
different grid monitors. Each fit permits residual phase noise, an unknown
constant recorder bias and subsecond alignment error. The model never reads
location, time or camera metadata. Scores are used for ranking only.
"""
from functools import lru_cache
import hashlib
from pathlib import Path

import numpy as np
from scipy import linalg as la
from scipy.special import logsumexp

MODEL = Path(__file__).resolve().parents[1]/'models'/'transfer.npz'
CHECKSUM = '26ad7a872651f7c120a008394ae9bae928549661ad5b4aaae1903b4ad989f50d'
SIGMA = .525
ALIGN = np.arange(-12, 13, 2)
CASES = ((1, .25), (1, .8), (1, 2.), (2, .60), (2, 2.), (3, 1.))


@lru_cache(maxsize=1)
def profiles():
    if hashlib.sha256(MODEL.read_bytes()).hexdigest() != CHECKSUM:
        raise ValueError('The regional profiles failed their integrity check.')
    with np.load(MODEL, allow_pickle=False) as data:
        return data['profiles']


def smoothing():
    """Impulse response of the interpolation and camera phase estimator."""
    t = np.arange(-40, 41)*.1
    w = np.exp(-.5*(t/SIGMA)**2)
    a = np.maximum(1.-abs(t[None, :]-np.arange(-6, 7)[:, None]), 0.)
    kernel = a@w
    return kernel/kernel.sum()


def covariance(x, y, lag):
    return lag[(y[None, :]-x[:, None])+lag.size//2]


def whiten(b):
    h = la.cholesky(b, lower=True)
    return la.solve_triangular(h, np.eye(len(b)), lower=True), np.log(h.diagonal()).sum()


@lru_cache(maxsize=24)
def factors(n, case, noise):
    if not 12 <= n <= 180:
        raise ValueError('Unsupported profile length')
    m = profiles()[case]
    k = np.arange(n)
    t = k[2:-2]
    h = smoothing()
    # Correlated instantaneous-frequency error from differencing a
    # slowly varying optical phase disturbance.
    dx = np.arange(-60, 61)/10
    du = np.exp(-.5*dx**2/(SIGMA**2+.32**2))*dx
    band = np.correlate(du, du, 'full')
    band = band[len(band)//2::10]/band.max()
    color = la.toeplitz(np.pad(band, (0, n))[:len(t)])
    a = covariance(k, k, m[0, 0])+.035*np.eye(n)
    b = covariance(t, t, np.convolve(m[1, 1], np.convolve(h, h), 'same'))+2.5**2
    b += noise**2*color+.035*np.eye(len(t))
    cross = covariance(k, t, np.convolve(m[0, 1], h, 'same'))
    prediction = la.solve(a, cross, assume_a='pos')
    w, det = whiten(b-cross.T@prediction)
    v, ref = whiten(b)
    return prediction@w.T, w, v, ref-det


def components(y, references):
    """Compare the conditional and unconditional error on the same interval."""
    r = np.asarray(references, float)
    n = r.shape[1]
    if len(y) != n*10:
        raise ValueError('Mismatched reference and observation lengths')
    q = y[10*np.arange(2, n-2)+ALIGN[:, None]]
    for case, noise in CASES:
        model, w, v, scale = factors(n, case, noise)
        z, estimate = q@w.T, r@model
        loss = (np.sum(estimate**2, axis=1)[:, None]+np.sum(z**2, axis=1)
                - 2*estimate@z.T)
        loss = np.maximum(loss, 1.e-6)
        baseline = max(1.e-6, float(np.mean(np.sum((q@v.T)**2, axis=1))))
        row = np.argmin(loss, axis=1)
        cost = loss[np.arange(len(row)), row]
        likelihood = .5*(baseline-cost)+scale
        normalized = .5*(n-4)*np.log(baseline/cost)+scale
        yield likelihood, normalized, cost, ALIGN[row]/10.


def support(y, references):
    fits = np.asarray(list(components(y, references)))
    scores = .70*fits[:, 0]+.30*fits[:, 1]
    best = scores.argmax(0)
    idx = np.arange(len(best))
    return (logsumexp(scores, axis=0), fits[best, 2, idx], fits[best, 3, idx])
