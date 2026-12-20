"""Optional Metal search for the one-second, absolute-frequency plans.

The native API accepts only bounded numerical arrays and returns a short
list of offsets and their filtered samples. It has no access to the media
or its metadata. Other platforms use rolling.py unchanged.
"""
from functools import lru_cache
import ctypes
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

import numpy as np

DIRECTORY = Path(__file__).resolve().parents[1]/'native'
LIB = DIRECTORY/('metal-'+platform.machine()+'.dylib')
SUPPORTED = (sys.platform == 'darwin' and platform.machine() == 'arm64'
             and int(platform.mac_ver()[0].split('.')[0]) >= 14)


def build():
    if not SUPPORTED:
        return
    compiler = shutil.which('clang++')
    if not compiler:
        raise FileNotFoundError('The optional Metal library requires clang++.')
    with tempfile.TemporaryDirectory(dir=DIRECTORY) as folder:
        target = Path(folder)/LIB.name
        subprocess.run([compiler, '-O3', '-std=c++17', '-fobjc-arc', '-dynamiclib',
                        '-framework', 'Foundation', '-framework', 'Metal',
                        str(DIRECTORY/'metal.mm'), '-o', str(target)],
                       check=True, timeout=90)
        target.replace(LIB)
    library.cache_clear()


@lru_cache(maxsize=1)
def library():
    if not SUPPORTED or not LIB.is_file():
        return None
    try:
        lib = ctypes.CDLL(str(LIB))
        lib.chronos_metal_version.argtypes = []
        lib.chronos_metal_version.restype = ctypes.c_int
        if lib.chronos_metal_version() != 1:
            return None
        lib.chronos_metal_ready.argtypes = []
        lib.chronos_metal_ready.restype = ctypes.c_int
        lib.chronos_metal_clear.argtypes = []
        lib.chronos_metal_clear.restype = None
        c, u, f = ctypes.c_int, ctypes.c_uint, ctypes.c_double

        def vec(dtype, dims=1, output=False):
            flags = ['C_CONTIGUOUS','ALIGNED']
            if output:
                flags.append('WRITEABLE')
            return np.ctypeslib.ndpointer(dtype, ndim=dims, flags=flags)

        lib.chronos_metal_block.argtypes = [
            vec(np.int16), u, vec(np.float32), u, u, u,
            vec(np.float64, 2), u, f, f, f, f, c,
            vec(np.float32, output=True), vec(np.int32, output=True),
            vec(np.float32, 2, output=True)]
        lib.chronos_metal_block.restype = c
        return lib if lib.chronos_metal_ready() else None
    except (OSError, AttributeError):
        return None


def available():
    return (SUPPORTED and not os.getenv('CHRONOS_NUMPY') and not os.getenv('CHRONOS_CPU')
            and library() is not None)


def clear():
    if library.cache_info().currsize:
        lib = library()
        if lib:
            lib.chronos_metal_clear()


def projections(p):
    """Same bounded continuous alignment as rolling.scan.

    Along a direction d, the minimum squared distance is a scalar
    quadratic. Store the dual of d for the cross term. Its sum vanishes,
    so the constant part of the window can be handled separately.
    """
    base = np.asarray(p.values, dtype='d')
    q = np.zeros((len(base), 2), dtype='d')
    q[:, 0] = base
    curve = mean = 0.
    if p.variants:
        a, b = p.variants
        y = base+.35*(.5*(a+b)-base)
        d = .5*(b-a)
        if np.ptp(d) >= 1.e-5 and np.ptp(y) >= 1.e-5:
            q[:, 0] = y
            mean = float(d.mean())
            z = d-mean
            dual = p.alpha*z
            dual[1:] += np.diff(d)
            dual[:-1] -= np.diff(d)
            q[:, 1] = dual
            curve = max(1.e-10, float(z@dual)+len(d)*p.alpha*p.anchor*mean**2)/len(d)
    return q, curve, mean


def search(x, p, taps, limit):
    """Return None if the CPU should handle this block."""
    w, radius = len(p.values), len(taps)//2
    if (p.rate != 1 or not 0 <= p.anchor <= 1 or not .01 <= p.alpha <= 10
            or not 3 <= w <= 900 or not w+2*p.guard <= len(x) <= 2_700_000
            or not 1 <= radius <= p.guard <= 32 or len(taps) != 2*radius+1
            or not 1 <= limit <= 512 or not 1 <= p.stride <= 1000
            or (p.variants and w > 64)
            or x.dtype != np.int16 or x.ndim != 1 or not x.flags.c_contiguous
            or not x.flags.aligned or not available()):
        return None
    taps = np.ascontiguousarray(taps, dtype='f')
    q, curve, mean = projections(p)
    if not np.all(np.isfinite(q)) or np.max(abs(q[:, 0])) > 500:
        return None
    pos = np.full(limit, -1, dtype=np.int32)
    scores = np.full(limit, -1.e35, dtype=np.float32)
    values = np.empty((limit, w), dtype=np.float32)
    count = library().chronos_metal_block(x, len(x), taps, radius, p.guard, p.stride,
                                          q, w, p.alpha, p.anchor, curve, mean, limit,
                                          scores, pos, values)
    if count < 0:
        return None
    idx = np.flatnonzero(pos >= 0)
    if (count > len(x)-w-2*p.guard+1 or bool(len(idx)) != bool(count)
            or not np.all(np.isfinite(scores[idx]))
            or not np.all(np.abs(values[idx]) <= 501)
            or np.any(pos[idx] < p.guard)
            or np.any(pos[idx]+w+p.guard > len(x))):
        return None
    return pos[idx], scores[idx], values[idx], int(count)


if __name__ == '__main__' and sys.argv[1:] == ['--build']:
    build()
    if SUPPORTED:
        print('Metal search ready.' if available() else 'Metal unavailable. Using the CPU.')
