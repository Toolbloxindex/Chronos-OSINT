"""Compact subsecond measurements for short-list alignment.

One optional byte stores a small correction to the whole-second mean and
the measured difference between the two half seconds. Zero means no extra
detail. No code ever creates a measurement for an absent second.
"""
import numpy as np

_POSITIVE = np.array([0., .125, .25, .375, .5, .625, .75, 1., 1.25,
                      1.5, 2., 2.5, 3.25, 4.5])
LEVELS = np.r_[-_POSITIVE[:0:-1], _POSITIVE]
EDGES = (LEVELS[:-1]+LEVELS[1:])*.5
MAXCODE = 9*len(LEVELS)


def encode(base, left, right, valid):
    """Inputs in millihertz. Both halves must have actual observations."""
    midpoint = (left+right)*.5
    delta = (right-left)*.5
    tick = np.rint((midpoint-base)*8)
    use = valid & (np.abs(tick)<=4) & (np.abs(delta)<=5.25)
    result = np.zeros(base.shape, np.uint8)
    result[use] = 5+tick[use].astype(np.int16)+9*np.searchsorted(EDGES,delta[use])
    return result


def decode(raw, code):
    """Return left and right means for each second as a flat time axis."""
    if raw.shape!=code.shape or not code.size or code.max()>MAXCODE:
        raise ValueError('Invalid subsecond reference.')
    t = code.astype('i2')-1
    # Zero deliberately falls back to the observed coarse sample.
    mean = np.where(t>=0,(t%9-4)*.125,0.)+raw
    d = np.where(t>=0,LEVELS[t//9],0.)
    return np.stack((mean-d,mean+d),axis=-1).reshape(*raw.shape[:-1],-1)
