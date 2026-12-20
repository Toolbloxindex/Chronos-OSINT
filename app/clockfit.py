"""Estimate the frame clock inside 1/600 s presentation time bins.

For videos with both a regular cadence and quantized times a straight
line is preferable. This solver targets an irregular clock with a visible
sequence of rounding transitions. Only the relative PTS enter the fit.
"""
from __future__ import annotations

import numpy as np
from scipy import linalg, ndimage as ndi


def fit(t, rate, residual):
    """Return coarse and refined frame times, preserving dropped frames."""
    if residual <= .0017:
        return None
    fps = round(rate)
    if fps not in (24, 30, 60) or len(t) < 3 or abs(fps-rate) > .12:
        return None
    index = np.r_[0., np.cumsum(np.maximum(np.rint(np.diff(t)*fps), 1))]
    nominal = index/fps
    y = (t-nominal)*600.
    bins = y-y[0]
    if np.max(abs(bins-bins.round())) > .003:
        return None
    change = np.diff(y)
    j = np.flatnonzero(abs(change) > .5)
    if len(j) < 2 or np.max(abs(change)) > 2.02:
        return None
    # The midpoint of a change in the quantized offset identifies
    # a crossing of a rounding boundary. Include both the bin-centre
    # observations and these more precise constraints.
    step = .20
    x = nominal/step
    n = int(x[-1])+2
    z = np.r_[x, .5*(x[j]+x[j+1])]
    obs = np.r_[y, .5*(y[j]+y[j+1])]
    base = z.astype(int)
    frac = z-base
    sparse = len(j)/(t[-1]+1.e-6) <= .43
    sigma, length, power = (.08, 2.7, 1.35) if sparse else (.02, 4., 1.)
    weights = np.r_[np.full(len(y), .025/fps), np.full(len(j), sigma**-2)]

    def binsum(v):
        return np.bincount(base, weights=v, minlength=n)

    def smooth(w, readings, curvature):
        # Banded normal equations for piecewise linear interpolation
        # with penalties on the first two differences of the clock.
        mat = np.zeros((3, n))
        rhs = binsum(w*readings*(1-frac))
        rhs[1:] += binsum(w*readings*frac)[:-1]
        mat[0] = binsum(w*(1.-frac)**2)+1.e-8
        mat[0, 1:] += binsum(w*frac*frac)[:-1]
        mat[1] = binsum(w*frac*(1.-frac))
        mat[0, :-2] += curvature
        mat[0, 1:-1] += 4*curvature
        mat[0, 2:] += curvature
        mat[1, :-2] -= 2*curvature
        mat[1, 1:-1] -= 2*curvature
        mat[2, :-2] += curvature
        mat[0, 1:] += .015/step
        mat[0, :-1] += .015/step
        mat[1, :-1] -= .015/step
        return linalg.solveh_banded(mat, rhs, lower=True, check_finite=False)

    strength = .025*length**4/step**3
    h = smooth(weights, obs, strength)
    lo, hi = y-.49, y+.49
    for i in range(8):
        pred = h[base]*(1-frac)+h[base+1]*frac
        f = pred[:len(y)]
        delta = f-np.clip(f, lo, hi)
        beyond = abs(delta) > 1.e-6
        w, r = weights.copy(), obs.copy()
        w[:len(y)][beyond] += (8+i)/fps/sigma
        r[:len(y)][beyond] = f[beyond]-delta[beyond]
        accel = np.diff(h, n=2)/step**2
        penalty = strength*(1+(accel/.03)**2)**((power-2)/2)
        h += .8*(smooth(w, r, penalty)-h)
    coarse = nominal+ndi.gaussian_filter1d(t-nominal, fps*.8)
    fine = nominal+np.interp(x, np.arange(n), h)/600.
    if np.max(abs(fine-t)) > .002 or not np.all(np.diff(fine) > 0):
        return None
    return coarse, fine
