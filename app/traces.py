"""Signal-only interface between extraction and time retrieval.

Values are in millihertz relative to nominal grid frequency. A Trace stores
a sample at each tenth of a second, indexed from the beginning of the cut.
No calendar, media identifier, filename or device model belongs here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

# High-rate archives retain the faster changes tracked by a clear 120 Hz
# lamp. Keep this bandwidth identical in phase extraction and reference fit.
LIGHT_BAND = .60


class WeakSignal(ValueError):
    """The selected stream cannot supply a stable signature."""


def rms(x):
    return float(np.mean(np.square(x))**.5)


def corr(x, y):
    x = x - x.mean()
    y = y - y.mean()
    scale = np.linalg.norm(x)*np.linalg.norm(y)
    return float(np.clip((x@y)/scale, -1, 1)) if scale > 1e-10 else 0.


def unit(y):
    return (y-y.mean()) / max(y.std(), 1.e-7)


def rounded(x, places=2):
    return round(float(x), places) if math.isfinite(float(x)) else None


@dataclass
class Trace:
    kind: str
    y: np.ndarray
    info: dict
    profile: np.ndarray
    quality: float
    # Relative mode permits unknown optical gain due to near-zero aliasing.
    relative: bool = False
    # Within-clip start of a selected continuous portion, in seconds.
    start: int = 0
    # Native smoothing bandwidth, Gaussian-equivalent seconds.
    sigma: float = 1.6
    notes: list[str] = field(default_factory=list)
    phasors: tuple | None = None  # optional, in-memory audio confirmation only
    spectrum: tuple | None = None  # wider, unselected harmonic observations
    cross_check: tuple | None = None  # optional audio test of optical candidates
    optical: np.ndarray | None = None  # high-resolution illumination slope
    phase_path: tuple | None = None  # frequency estimate from the observed phase lags
    rapid: np.ndarray | None = None  # faster measurement of a very clear carrier
    rotations: tuple | None = None  # local phase differences in a moving shot

    def __post_init__(self):
        if self.y.ndim != 1 or len(self.y) < 80:
            raise WeakSignal('Use a continuous excerpt of at least eight seconds.')
        if not np.all(np.isfinite(self.y)) or not np.isfinite(self.quality):
            raise WeakSignal('No stable grid signal could be measured.')
        if self.y.std() < .001:
            raise WeakSignal('No measurable change in grid frequency.')
        self.quality = float(np.clip(self.quality, 0, 1))

    @property
    def seconds(self):
        return len(self.y)//10

    def summary(self):
        return dict(self.info, kind=self.kind, relative=self.relative, seconds=self.seconds,
                    start=self.start, variation_mhz=rounded(self.y.std()),
                    average_mhz=rounded(self.y.mean()), notes=self.notes.copy())


def useful_span(profile, minimum=60):
    """Prefer a long continuous piece. Drop a sustained loss of signal.

    Input is one [0,1] measurement per second. Selection uses only local
    recording quality. It is independent of every reference and search score.
    """
    n = len(profile)
    if n < max(100, minimum*1.5):
        return 0, n
    q = np.clip(np.asarray(profile), 0, 1)
    peak = float(np.percentile(q, 80))
    if peak < .24:
        return 0, n
    score = np.cumsum(np.r_[0., q - max(.20, .52*peak)])
    # Maximum-subarray scan with a minimum duration constraint.
    starts = np.minimum.accumulate(score[:-minimum])
    b = int(np.argmax(score[minimum:]-starts)) + minimum
    a = int(np.argmin(score[:b-minimum+1]))
    a = 0 if a < 12 else a
    b = n if n-b < 12 else b
    if b-a > n*.94 or q[a:b].mean() < q.mean()*1.08:
        return 0, n
    return a, b
