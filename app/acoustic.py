"""CPU evaluation of the synthetic acoustic residual estimator."""
import hashlib
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.special import expit, softmax
from audio_features import acoustic_features

MODEL = Path(__file__).resolve().parents[1] / 'models' / 'acoustic.npz'
CHECKSUM = 'd7276bf6a2e06c75d5f3a3edd9abdc92d1531f621625df5888bbdd12bfb2e370'
RATES = (1, 2, 4)
DEPTH = (1, 2, 4, 8, 16, 8, 4, 2, 1)


@lru_cache(maxsize=1)
def weights():
    if hashlib.sha256(MODEL.read_bytes()).hexdigest() != CHECKSUM:
        raise ValueError('The acoustic model failed its integrity check.')
    with np.load(MODEL, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def infer(lines, aux):
    w = weights()

    def linear(x, prefix, d=0):
        kernel = w[prefix+'.weight']
        bias = w[prefix+'.bias']
        y = x @ kernel[:, :, int(d>0)].T + bias
        if d and len(y) > d:
            y[d:] += x[:-d] @ kernel[:, :, 0].T
            y[:-d] += x[d:] @ kernel[:, :, 2].T
        return y

    def activate(x):
        return x * expit(x)

    def series(x, name, rates):
        y = x
        for index, dilation in enumerate(rates):
            layer = f'{name}.{index}'
            u = activate(linear(y, layer+'.filter', dilation))
            y = y + .55 * linear(u, layer+'.mix')
        return y

    z = activate(linear(lines, 'start'))
    y = linear(series(z, 'encoder', RATES), 'line')
    a = softmax(y[:, :, :3], axis=1)
    pooled = (a.transpose(0, 2, 1) @ y[:, :, 3:]).reshape(len(y), 48)
    first = activate(linear(np.concatenate([pooled, aux], axis=-1), 'fuse'))
    return linear(series(first, 'temporal', DEPTH), 'read')


def ensemble(lines, aux, count=4):
    # A sign reflection also conjugates the line residual. Reversing time
    # exchanges the two boundaries and changes the sign of the first
    # derivative. All four transforms contribute to one estimate.
    estimates = []
    for reverse, reflect in ((False,False),(False,True),(True,False),(True,True))[:count]:
        x = lines.copy()
        q = aux.copy()
        if reverse:
            x = x[::-1]
            q = q[::-1]
            q[:,3] *= -1.
            q[:,[8,9]] = q[:,[9,8]]
        if reverse != reflect:
            x[:,:,[1,3,4]] *= -1.
        if reflect:
            q[:,:5] *= -1.
        pred = infer(x,q)
        if reverse:
            pred = pred[::-1]
        if reflect:
            pred[:,:2] *= -1.
        estimates.append(pred)
    return np.mean(estimates, axis=0)


def estimate(raw, side, orders, reference, count=4):
    lines, aux, base = acoustic_features(raw, side, orders, reference)
    pred = ensemble(lines, aux, count)
    centers = np.arange(len(base))*5+2
    delta = pred[:,:2]-pred[:,:2].mean(0)
    y = np.column_stack([np.interp(np.arange(len(reference)), centers, base+d) for d in delta.T])
    return y, pred[:,2]


def denoise(raw, side, orders, reference):
    """Correct small fluctuations only. Preserve the measured mean and
    retain the input on weak, flat or inconsistent observations.
    """
    if not .65 < np.std(reference) < 70.:
        return None
    tracks, _ = estimate(raw, side, orders, reference)
    delta = tracks[:, 0] - reference
    delta -= delta.mean()
    scale = np.std(delta)
    if not np.isfinite(scale) or scale > min(4., .7*np.std(reference)):
        return None
    return reference + delta, float(scale)
