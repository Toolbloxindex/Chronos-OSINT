"""Exhaustive signal search with bounded memory and explicit gap handling.

Search one second at a time in the European archives. On the Korean study
days we retain five samples per second for fast optical variations. All
comparisons use real units except in the relative optical model.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
import os

import numpy as np
from scipy import ndimage as ndi

import accelerator
import carrier_match
import halves
import interarea
import motion_match
import rolling
import regional
from hum import RAPID_SIGMA, phase_fit, broad_fit, cross_support, line_support
from archive import DEFAULT
from bank import blocks, intervals, bounded_map, four_second_runs
from capture import Cancelled
from traces import LIGHT_BAND, Trace, corr, rounded

DEFAULT_WORKERS = min(4, max(1, (os.cpu_count() or 2)-1))


@lru_cache(maxsize=8)
def fir(sigma):
    # The original 5-tap prefilter models approximately 0.8 seconds.
    if sigma in (.67, .92):
        v = np.exp(-.5*(np.arange(-2, 3)/sigma)**2)
        return (v/v.sum()).astype('f')
    if sigma <= .86:
        return np.array([.025, .225, .5, .225, .025], dtype='f')
    residual = np.sqrt(sigma*sigma-.65)
    k = round(2.9*residual)
    w = np.exp(-.5*(np.arange(-k, k+1)/residual)**2)
    return np.convolve(fir(.8), w/w.sum()).astype('f')


@dataclass
class Plan:
    trace: Trace
    values: np.ndarray
    rate: float
    sigma: float
    trim: int
    alpha: float
    anchor: float
    guard: int
    stride: int
    variants: tuple = ()

    @property
    def delay(self):
        return self.trace.start+self.trim/self.rate

    @property
    def keep(self):
        return 800 if self.trace.relative else 256


def plan(trace, high_rate=False):
    if (high_rate and trace.kind == 'video' and not trace.relative
            and getattr(trace, 'rapid', None) is not None):
        # Compare absolute illumination and a measured 10 Hz reference on
        # the same 200 ms lattice. Discard one second at either edge.
        rate = 5
        q = np.ascontiguousarray(trace.rapid[::2][rate:-rate], dtype=float)
        guard = max(rate, int(np.ceil(4*LIGHT_BAND*rate)))
        return Plan(trace, q, rate, LIGHT_BAND, rate, 1., .04, guard, 4)
    if trace.kind == 'video' and trace.info.get('moving') and not high_rate:
        # The motion network estimates the absolute grid frequency and
        # uses a 1.6 s bandwidth. Preserve the recorder's level as evidence.
        q = trace.y[35:-30:10]
        return Plan(trace, q, 1, 1.6, 3, 4., .20, len(fir(1.6))//2, 6)
    if trace.kind == 'video' and trace.optical is not None and not high_rate and trace.sigma < 1:
        trim = 1 if trace.seconds <= 23 else 2
        grid = np.arange(trim, trace.seconds-trim)*10+5
        variants = ()
        if trace.seconds <= 35:
            ticks = np.arange(len(trace.optical))
            variants = tuple(np.interp(grid+dt, ticks, trace.optical) for dt in (-4.5, 4.5))
        return Plan(trace, trace.optical[grid], 1, .67, trim, 4., .0004, 3, 5, variants)
    if (trace.kind == 'video' and trace.optical is not None and not high_rate
            and trace.seconds <= 55):
        sg = 1.04
        compact = ndi.gaussian_filter1d(trace.optical, 10*np.sqrt(sg**2-.525**2), mode='nearest')
        return Plan(trace, compact[20:-20:10], 1, sg, 2, 2.8, .006, len(fir(sg))//2, 6)
    if trace.kind == 'audio' and trace.sigma < 1:
        fine = trace.sigma < .7
        # The 0.1 s Fourier bins have centres at .05, .15, ... so average
        # neighbouring measurements to sample at the exact half second.
        q = (trace.y[4::10]+trace.y[5::10])*.5
        trim = 1 if fine else 2
        sigma = .67 if fine else .92
        guard = int(np.ceil(4*sigma)) if high_rate else 3
        variants = ()
        if trace.seconds <= 60:
            variants = tuple(trace.y[j::10][trim:-trim] for j in (0, 9))
        return Plan(trace, q[trim:-trim].astype(float), 1, sigma, trim, 3.,
                    .0002 if fine else .003, guard, 5, variants)
    fast = high_rate and trace.relative
    rate = 5 if fast else 1
    sigma = .28 if fast else 1.6
    y = trace.y
    if trace.sigma < sigma-.02:
        y = ndi.gaussian_filter1d(y, 10*np.sqrt(sigma*sigma-trace.sigma**2), mode='nearest')
    phase = 5 if trace.kind == 'audio' and rate == 1 else 0
    q = y[phase::10//rate]
    trim = 3 if fast else (2 if trace.seconds >= 12 else 1)
    if trace.kind == 'audio' and trace.seconds >= 36:
        # Phase velocity is uncertain at the ends. Direct carrier checks
        # below still use the full duration, including those edges.
        trim = 4
    q = np.ascontiguousarray(q[trim:-trim], dtype=float)
    if trace.relative:
        alpha, anchor = (.18 if fast else .28)/rate**2, -1.
    else:
        alpha, anchor = 1., .010 if trace.spectrum is not None else .045
    guard = int(np.ceil(4*sigma*rate)) if high_rate else len(fir(sigma))//2
    guard = max(guard, trim)
    return Plan(trace, q, rate, sigma, trim, alpha, anchor, guard, 5 if fast else 6)


SPARSE_MINIMUM = 120


def sparse_plan(trace):
    """Query that can only be used on regularly spaced four-second data."""
    if trace.seconds < SPARSE_MINIMUM or trace.info.get('moving'):
        return None
    y = trace.y
    if trace.sigma < 1.6:
        y = ndi.gaussian_filter1d(y, 10*np.sqrt(1.6**2-trace.sigma**2), mode='nearest')
    offset = 0 if trace.kind != 'audio' else 4.5
    indices = np.arange(4, trace.seconds-3, 4)*10+offset
    def at(delta):
        return np.interp(indices+delta, np.arange(len(y)), y)
    choices = at(-13), at(0), at(13)
    if min(np.std(q) for q in choices) < .02:
        return None
    return Plan(trace, choices[1], .25, 1.6, 1, 1.,
                -1. if trace.relative else .045, 1, 2, (choices[0], choices[2]))


@dataclass
class Table:
    """Best surviving offsets and their aligned reference snippets."""
    plan: Plan
    starts: np.ndarray
    scores: np.ndarray
    refs: np.ndarray
    count: int
    raw: np.ndarray | None = None
    detail: np.ndarray | None = None
    extra: Table | None = None

    @classmethod
    def empty(cls, p):
        return cls(p, np.empty(0), np.empty(0), np.empty((0, len(p.values)), 'f'), 0)

    def filter(self, keep):
        extra = None
        if self.extra is not None:
            if not callable(keep):
                raise ValueError('Filter both motion searches with a time predicate.')
            extra = self.extra.filter(keep)
        if callable(keep):
            keep = keep(self.starts)
        return Table(self.plan, self.starts[keep], self.scores[keep], self.refs[keep], self.count,
                     None if self.raw is None else self.raw[keep],
                     None if self.detail is None else self.detail[keep],extra)

    def merge(self, other):
        if other.extra is not None:
            if self.extra is None:
                self.extra = Table.empty(other.extra.plan)
            self.extra.merge(other.extra)
        self.count += int(other.count)
        if not len(other.scores):
            return
        if len(self.scores) >= self.plan.keep and other.scores.max() <= self.scores.min():
            return
        if self.detail is not None or other.detail is not None:
            shape = (len(self.starts), self.plan.trace.seconds)
            before = self.detail if self.detail is not None else np.zeros(shape,'u1')
            after = other.detail if other.detail is not None else np.zeros((len(other.starts),shape[1]),'u1')
            self.detail = np.concatenate((before,after))
        self.scores = np.concatenate((self.scores, other.scores))
        self.starts = np.concatenate((self.starts, other.starts))
        self.refs = np.concatenate((self.refs, other.refs))
        if other.raw is not None:
            self.raw = other.raw if self.raw is None else np.concatenate((self.raw, other.raw))
        if len(self.scores) > self.plan.keep:
            k = self.plan.keep
            idx = np.argpartition(self.scores, -k)[-k:]
            self.starts, self.scores, self.refs = self.starts[idx], self.scores[idx], self.refs[idx]
            if self.raw is not None:
                self.raw = self.raw[idx]
            if self.detail is not None:
                self.detail = self.detail[idx]


def prepare_band(raw, input_rate, p):
    if input_rate == 1:
        return rolling.filtered(raw, fir(p.sigma))
    if input_rate % p.rate:
        raise ValueError('The reference sample rate is incompatible with this query.')
    # The validity mask is reduced by OR, never point-sampled.
    factor = input_rate//p.rate
    good = np.isfinite(raw) & (np.abs(raw) <= 500)
    r = ndi.gaussian_filter1d(np.where(good, raw, 0).astype('f'), input_rate*p.sigma)
    n = len(raw)//factor
    invalid = ~good[:n*factor].reshape(n, factor).all(1)
    prefix = np.empty(n+1, dtype='i')
    prefix[0] = 0
    np.cumsum(invalid, dtype='i', out=prefix[1:])
    return np.ascontiguousarray(r[:n*factor:factor]), prefix


def search_prepared(start, r, bad, overlap, p, k=28, raw=None):
    """Use every eligible start. Retain one maximum per small time bin."""
    n = len(p.values)
    skip = max(0, overlap - (n+2*p.guard-1))
    if len(r)-skip < n+2*p.guard:
        return Table.empty(p)
    pos, scores, count = rolling.scan(r[skip:], bad[skip:], p.values, alpha=p.alpha,
                                      anchor=p.anchor, guard=p.guard, stride=p.stride,
                                      variants=p.variants, limit=k,
                                      continuous=bool(p.variants) and p.rate==1 and p.anchor>=0)
    if not count:
        return Table.empty(p)
    idx = np.flatnonzero(pos >= 0)
    offset = pos[idx]+skip
    windows = np.lib.stride_tricks.sliding_window_view(r, n)[offset]
    ts = start+offset.astype('d')/p.rate-p.delay
    samples = None
    if (p.trace.phasors is not None or p.trace.optical is not None
            or p.trace.rotations is not None) and raw is not None and p.rate == 1:
        samples = np.lib.stride_tricks.sliding_window_view(raw, p.trace.seconds)[offset-p.trim]
    elif p.trace.cross_check is not None and raw is not None and p.rate == 5:
        # Preserve subsecond phase for the best high-rate light windows.
        parts = np.lib.stride_tricks.sliding_window_view(raw, p.trace.seconds*10)[(offset-p.trim)*2]
        ph = np.cumsum(parts, dtype=float, axis=1)*.1
        samples = ph.reshape(len(parts), p.trace.seconds, 10).mean(2)
    return Table(p, ts, scores[idx], windows, count, samples)


def search_accelerated(start, raw, overlap, p, k=28):
    """The same calendar, masking and alignment as search_prepared at 1 Hz."""
    w = len(p.values)
    skip = max(0, overlap-(w+2*p.guard-1))
    if len(raw)-skip < w+2*p.guard:
        return Table.empty(p)
    result = accelerator.search(raw[skip:], p, fir(p.sigma), k)
    if result is None:
        return None
    pos, scores, windows, count = result
    if not count:
        return Table.empty(p)
    offset = pos+skip
    samples = None
    if p.trace.phasors is not None or p.trace.optical is not None or p.trace.rotations is not None:
        samples = np.lib.stride_tricks.sliding_window_view(raw, p.trace.seconds)[offset-p.trim]
    return Table(p, start+offset.astype('d')-p.delay, scores, windows, count, samples)


def lookup_block(chunk, plans, cancel=None, per_block=28):
    start, raw, overlap, hz = chunk
    result, cache = {}, {}
    for key, p in plans.items():
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        if len(raw)*p.rate < (len(p.values)+2*p.guard)*hz:
            result[key] = Table.empty(p)
            continue
        if (hz == 1 and p.rate == 1 and p.anchor >= 0 and len(raw) >= 100_000
                and accelerator.available()):
            found = search_accelerated(start, raw, overlap, p, per_block)
            if found is not None:
                result[key] = found
                continue
        band = (p.rate, p.sigma)
        if band not in cache:
            cache[band] = prepare_band(raw, hz, p)
        r, bad = cache[band]
        result[key] = search_prepared(start, r, bad, overlap*p.rate//hz, p,
                                      k=max(per_block, 256 if p.trace.relative and hz > 1 else 0),
                                      raw=raw if p.rate == 5 else raw[::hz])
    return result


def lookup_sparse(chunk, plans, cancel=None):
    """Search measured four-second samples directly, on a separate scale."""
    start, raw, overlap, hz = chunk
    result = {}
    if hz != 1 or not plans:
        return result
    for origin, samples in four_second_runs(raw):
        r, bad = rolling.filtered(samples, [.08, .84, .08])
        for key, p in plans.items():
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            extra = max(0, (overlap-origin+3)//4)
            t = search_prepared(start+origin, r, bad, extra, p, k=96)
            if t.count:
                if key not in result:
                    result[key] = Table.empty(p)
                result[key].merge(t)
    return result


def load_detail(items, tables, cancel=None):
    """Fetch half seconds only for accurate short measurements.

    The monthly scan remains at one second. Each retained start names
    the beginning of the file, so account for any selected excerpt before
    fetching its observations. Handle clips crossing a UTC month boundary.
    """
    from bank import DAY
    index = {day:(i,day-b.start//DAY) for i,b in enumerate(items) if getattr(b,'has_detail',False)
             for day in range(b.start//DAY,b.end//DAY)}
    if not index:
        return
    requests = {}
    for tab in tables.values():
        p = tab.plan
        if (p.rate!=1 or (p.sigma>=1 and not (items[0].grid=='nordic' and interarea.eligible(p)))
                or p.trace.seconds>60 or tab.raw is None
                or not len(tab.starts) or p.trace.relative):
            continue
        tab.detail = np.zeros(tab.raw.shape,'u1')
        for dst,stamp in zip(tab.detail,tab.starts.astype(np.int64)+p.trace.start):
            day,offset = divmod(int(stamp),DAY)
            first = min(len(dst),DAY-offset)
            parts = [(day,offset,dst[:first])]
            if first<len(dst):
                parts.append((day+1,0,dst[first:]))
            for d,x,part in parts:
                if d in index:
                    i,k = index[d]
                    requests.setdefault(i,{}).setdefault(k,[]).append((x,part))
    for i,days in requests.items():
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        for k,src in items[i].detail(days).items():
            for offset,dest in days[k]:
                dest[:] = src[offset:offset+len(dest)]


def search_grid(traces, grid, root=DEFAULT, begin=None, end=None, workers=DEFAULT_WORKERS,
                cancel=None, progress=None, sparse=None):
    """traces maps user-independent keys to numeric observations."""
    plans = {key: plan(trace, grid == 'kr') for key, trace in traces.items()}
    result = {k: Table.empty(p) for k, p in plans.items()}
    slower = {}
    if sparse is not None and grid == 'de':
        slower = {k: p for k, t in traces.items() if (p := sparse_plan(t)) is not None}
    if not plans:
        return result
    items = list(blocks(grid, root, begin, end))
    if not items:
        return result
    # Keep both proposal heaps independent. The underlying valid starts
    # and calendar are identical and must be counted only once.
    secondary = {}
    for key,p in list(plans.items()):
        if p.trace.rotations is not None and p.rate == 1 and p.trim == 3:
            uid = object()
            secondary[key] = uid
            alt = replace(p,values=motion_match.proposal(p.trace),alpha=.015,anchor=.12)
            plans[uid] = alt
            result[uid] = Table.empty(alt)
    margin = max(p.trace.seconds+2*p.guard for p in plans.values())+2
    n = len(items)
    per_block = min(256, max(28, 180//n))

    def search_one(chunk):
        main = lookup_block(chunk, plans, cancel, per_block)
        return main, lookup_sparse(chunk, slower, cancel)

    if not rolling.library():
        workers = 1
    chunks = intervals(items, margin, begin, end, workers=min(workers, 2))
    try:
        for i, (found, other) in enumerate(bounded_map(search_one, chunks, workers)):
            for key, new in found.items():
                result[key].merge(new)
            for key, new in other.items():
                if key not in sparse:
                    sparse[key] = Table.empty(slower[key])
                sparse[key].merge(new)
            if progress:
                progress((i+1)/n)
    finally:
        chunks.close()
    for key,uid in secondary.items():
        result[key].extra = result.pop(uid)
    if grid in ('nordic','ie'):
        load_detail(items,result,cancel)
    return result


def relative_scores(table, audio=None):
    """Regularize gain and offset with broad, bounded penalties.

    The geometric optical amplitude is uncertain. Audio, when available,
    can disambiguate otherwise similar high-rate patterns.
    """
    p = table.plan
    q = p.values
    r = table.refs.astype(float)
    means = r.mean(axis=1)
    y = q-q.mean()
    z = r-means[:, None]
    dq, dr = np.diff(q), np.diff(r, axis=1)
    scale = ((dr @ dq)+p.alpha*(z @ y))/(dq@dq+p.alpha*(y@y))
    seconds = p.trace.seconds
    weight = np.clip(16/seconds, .28, 1.2)
    score = -np.log(1-np.clip(table.scores.astype(float), -1, .999999))
    # At zero relative band speed the grid frequency equals the camera
    # sampling multiple, independent of the unknown optical gain. Loosen
    # that constraint when the zero crossing lies outside the excerpt.
    base = -500*p.trace.info.get('alias_hz', 0.)
    eta = abs(q.mean()-base)/(q.std()+1.)
    bias = means-q.mean()
    at_rest = bias-(q.mean()-base)*(scale-1)
    prior = .10*np.log1p((at_rest/(3*(1+.1*eta)))**2)
    prior += .055*np.log1p(((scale-1)/.22)**2)+.033*np.log1p((bias/5)**2)
    if audio is not None and audio.quality > .18:
        times = p.delay+np.arange(len(q))/p.rate-audio.start
        valid = (times >= 0) & (times < audio.seconds)
        if valid.mean() >= .65:
            x = np.interp(times[valid]*10, np.arange(len(audio.y)), audio.y)
            v = r[:, valid]
            difference = v - x
            a = difference.mean(1)
            support = np.clip((audio.info.get('db', 0)-1.5)/4, 0, 1)
            support *= float(audio.y.std() < 65)
            prior += support*(.09*np.log1p((a/3)**2)+.072*np.log1p(difference.var(1)/9))
    return score-weight*prior


def combined(tables, audio=None):
    """Rank candidates jointly across all requested grids."""
    pool = [(grid, t) for grid, t in tables.items() if len(t.scores)]
    if not pool:
        return None
    cols = ('starts', 'scores', 'refs')
    arrays = [np.concatenate([getattr(t, name) for _, t in pool]) for name in cols]
    raw = None
    detail = None
    if all(t.raw is not None for _, t in pool):
        raw = np.concatenate([t.raw for _, t in pool])
        if any(t.detail is not None for _,t in pool):
            detail = np.concatenate([t.detail if t.detail is not None
                                     else np.zeros(t.raw.shape,'u1') for _,t in pool])
    lookup = np.concatenate([np.full(len(t.scores), key) for key, t in pool])
    merged = Table(pool[0][1].plan, *arrays, sum(t.count for _, t in pool), raw, detail)
    return ranked(merged, audio, lookup)


def resilient(p, refs):
    """Reduce leverage of short disturbances in a second-by-second track.

    Fit a recorder offset with three iterations of Cauchy weighting. Include
    the first difference so that a slow drift alone cannot win the search.
    A long mismatch still incurs a cost at every sample.
    """
    x = refs.astype(float)-p.values
    center = x.mean(axis=1)
    for _ in range(3):
        weight = 1/(1+((x-center[:, None])/2.)**2)
        center = (x*weight).sum(1)/weight.sum(1)
    level = np.log1p(((x-center[:, None])/2.)**2).mean(1)
    step = np.log1p((np.diff(x, axis=1)/2.)**2).mean(1)
    loss = level+.65*step+.04*np.log1p((center/2.)**2)
    return -np.log(np.maximum(.00025, np.expm1(loss)))


def optical_fit(query, references):
    """Compare two time scales, allowing for the unknown subsecond alignment.

    Both signals are on a common sample lattice. Only the leading candidates
    are refined. The time correction uses the local slope of the reference
    and cannot cross a gap or move an interval by more than one sample.
    """
    def level(q, r, change):
        x = r-q
        v = np.gradient(r, axis=1)
        vc = v-v.mean(1, keepdims=True)
        shift = -(x*vc).sum(1)/((vc*vc).sum(1)+2.)
        shift = shift.clip(-1., 1.)
        x += shift[:, None]*v
        loss = x.var(1)+.045*x.mean(1)**2+change*(np.diff(x, axis=1)**2).mean(1)
        return -np.log(np.maximum(.001, loss)), shift
    refs = references.astype(float)
    a, shift = level(query, refs, 1.)
    # Changes over a few seconds can be regional. Require support from
    # the slower component shared over longer distances in the grid.
    b, soft = level(ndi.gaussian_filter1d(query, 1.4),
                    ndi.gaussian_filter1d(refs, 1.4, axis=1), .125)
    return (a+2*b)/3, (shift+2*soft)/3


def fine_audio_fit(p, references, rate=1):
    """Recheck a clean carrier against a continuous-time reference model.

    Interpolate only inside candidate windows that passed the gap mask.
    Apply the same effective bandwidth as in the measurement. Fit a small
    time displacement and a constant recorder bias, keeping rapid changes
    that are critical for short clips. Work in bounded batches.
    """
    x = p.trace.y
    sigma = p.trace.sigma
    cut = max(10, int(sigma*17))
    center = np.arange(cut, len(x)-cut)
    sample = (np.arange(len(x))-(5 if p.trace.kind == 'video' else 4.5))/10
    if rate!=1:
        sample = (sample+.5)*rate-.5
    left = np.floor(sample).astype(int)
    f = sample-left
    last = references.shape[1]-1
    low, high = left.clip(0, last), (left+1).clip(0, last)
    result = np.empty(len(references))
    seconds = np.empty_like(result)
    size = max(16, 100000//len(x))
    for j in range(0, len(references), size):
        raw = references[j:j+size].astype('d')
        dense = raw[:, low]*(1-f)+raw[:, high]*f
        r = ndi.gaussian_filter1d(dense, 10*sigma, axis=1, mode='nearest')
        c = r[:, cut:-cut]
        v = np.gradient(c, axis=1)
        v -= v.mean(1, keepdims=True)
        target = x[cut:-cut]
        move = ((target-c)*v).sum(1)/((v*v).sum(1)+1.e-5)
        for step in range(2):
            move = move.clip(-9., 9.)
            a = center[None, :]+move[:, None]
            i = np.floor(a).astype('i')
            here = np.take_along_axis(r, i, 1)
            speed = np.take_along_axis(r, i+1, 1)-here
            d = target-here-(a-i)*speed
            if not step:
                speed -= speed.mean(1, keepdims=True)
                move += (d*speed).sum(1)/((speed*speed).sum(1)+1.e-5)
        bias = .0003 if sigma < .7 else .003
        cost = d.var(1)+bias*d.mean(1)**2+15*(np.diff(d, axis=1)**2).mean(1)
        result[j:j+size] = -np.log(np.maximum(1.e-6, cost))
        seconds[j:j+size] = move/10
    return result, seconds


def optical_support(plan, references):
    """Retain local, long-range and cross-station evidence separately."""
    y = plan.trace.optical
    r = references.astype(float)
    slower = ndi.gaussian_filter1d(y, 10*np.sqrt(1.6**2-regional.SIGMA**2), mode='nearest')
    smooth = ndi.correlate1d(r, fir(1.6), axis=1, mode='nearest')[:, 2:-2]
    broad, shift = optical_fit(slower[20:-20:10], smooth)
    quick = replace(plan.trace, sigma=regional.SIGMA, y=y)
    fine, tight = fine_audio_fit(replace(plan, trace=quick), r)
    support, loss, sub = regional.support(y, r)
    weight = .85 if fine.max() > -.25 else .40
    # The profiles were fitted on a limited set of stations. Restrict
    # their influence and require independent fit checks in verdict.py.
    strength = .08+.32*np.clip((support.max()-21)/9, 0, 1)
    penalty = strength*np.log1p((support.max()-support)/3.)
    score = (1-weight)*broad+weight*fine-np.minimum(penalty, 1.)
    return score, shift, dict(regional=support, detail=fine, slow=broad)


def phase_check(p, refs, peak, other):
    """Test a selected time using a separate non-neural phase estimate.

    Both paths see the same photons. This test can veto a candidate,
    never increase its score or rehabilitate a weak result.
    """
    x, sd = p.trace.phase_path
    tick = (p.trim+np.arange(len(p.values)))*10+5
    observed = x[tick]
    weights = (sd[tick]/max(np.median(sd), 1.e-6)).clip(.65, 3.)**-4
    weights /= weights.mean()
    error = refs.astype(float)-observed
    mean = np.mean(error*weights, axis=1)
    var = np.mean(weights*(error-mean[:, None])**2, axis=1)
    cost = np.maximum(1.e-5, var+.2*mean**2)
    alternative = float(cost[other].min(initial=cost[peak]))
    return dict(lag_correlation=corr(observed, refs[peak]),
                lag_changes=corr(np.diff(observed), np.diff(refs[peak])),
                lag_fit=float(np.sqrt(var[peak])),
                lag_penalty=float(np.log(cost[peak]/alternative)))


def shape_budget(samples, starts):
    """Conservative repeat-pattern screen for short, quantized references.

    Two perfectly clean recordings can have identical sequences of
    integer changes on different days, even after clock correction.
    Compare the variation at the observed step size with the size of
    the search. Use the smaller of three Gaussian entropy estimates,
    including one-step prediction to discount smooth, repetitive ramps.
    This is a veto heuristic, not a probability or a confidence interval.
    """
    x = np.asarray(samples,dtype=float)
    step = max(1., float(np.diff(np.unique(x)).min(initial=10.)))
    changes = np.diff(x)/step
    slope = corr(changes[:-1],changes[1:])
    innovation = changes[1:]-np.clip(slope,-.80,.92)*changes[:-1]

    def amount(v):
        return .5*len(v)*np.log(2*np.pi*np.e*(np.var(v)+1/12))

    capacity = min(amount(changes), np.log(4.)+amount(np.diff(changes)),
                   np.log(4.)+amount(innovation))
    return float(capacity-np.log(max(1,starts)))


def carrier_checks(samples, starts, q, v):
    """Keep the ends of the window from deciding a short audio match.

    The first and last seconds influence the interpolation but are outside
    the direct fit. A quantized pattern can repeat exactly on its interior
    up to a constant clock offset. Check the information remaining there.
    On longer ramps, also measure residual motion with the trend removed.
    """
    stats = {}
    if len(samples) < 40:
        stats['shape_budget'] = min(shape_budget(samples,starts),
                                    shape_budget(samples[1:-1],starts))
    if len(q) >= 8:
        residual = q-v
        quick = residual-ndi.gaussian_filter1d(residual,2.)
        stats['carrier_residual_mhz'] = float(quick[2:-2].std())
    return stats


def rapid_check(table, lookup, peak, fine, fine_shift, valid):
    """Require half-second structure in the reference and in the sound.

    The leading interval must improve over its own one-second curve
    on two bandwidths. A second fit compares the faster observation with
    every retained rival, preserving the original shortlist and winner.
    """
    p = table.plan
    fast = replace(p,trace=replace(p.trace,y=p.trace.rapid,sigma=RAPID_SIGMA))
    rivals = (lookup!=lookup[peak]) | (abs(table.starts-table.starts[peak])>10)
    if not rivals.any():
        return {}
    coarse = fine_audio_fit(p,table.raw[peak:peak+1])[0][0]
    score,dt = fine_audio_fit(fast,table.raw)
    slow = score[peak]
    twice = halves.decode(table.raw[valid],table.detail[valid])
    score[valid],dt[valid] = fine_audio_fit(fast,twice,rate=2)
    # Express half-second measurements in their recorded 1/8 mHz units.
    # As at 1 Hz, the smallest observed step sets the effective resolution.
    detail = halves.decode(table.raw[peak],table.detail[peak])
    return dict(detail_budget=shape_budget(np.rint(detail*8),table.count),
                detail_gain=float(fine[peak]-coarse),
                detail_fit=float(fine[peak]),
                rapid_gain=float(score[peak]-slow),
                rapid_fit=float(score[peak]),
                rapid_margin=float(score[peak]-score[rivals].max()),
                rapid_shift_delta=float(abs(dt[peak]-fine_shift[peak])))


def ranked(table, audio=None, lookup=None):
    if not len(table.scores):
        return None
    p = table.plan
    if lookup is None:
        lookup = np.full(len(table.scores), '')
    phase_delta, carrier, optical_shift, fine_shift = None, None, None, None
    panel = None
    spatial = None
    subsecond = None
    if p.trace.relative:
        score = relative_scores(table, audio)
        if audio is not None and p.trace.cross_check is not None and table.raw is not None and p.rate == 5:
            panel = cross_support(p.trace.cross_check, table.raw)
            score -= .18*np.clip(16/p.trace.seconds, .33, 1.3)*np.log1p((panel.max()-panel)/2)
    else:
        # Distances, not probabilities. The log ratio compares the best fit
        # against the next distinct recording time in the same archive.
        score = -np.log(np.maximum(.001, -table.scores.astype('d')))
        if (p.rate == 1 and p.sigma >= 1 and table.raw is not None
                and p.trace.optical is not None and regional.MODEL.is_file()):
            score, optical_shift, spatial = optical_support(p, table.raw)
        elif p.rate >= 1 and p.trace.kind in ('video', 'both') and p.trace.seconds >= 18:
            score, optical_shift = optical_fit(p.values, table.refs)
        if p.rate >= 1 and p.trace.kind == 'audio' and p.sigma >= 1:
            score = .25*score+.75*resilient(p, table.refs)
        if table.raw is not None and p.trace.phasors is not None and p.sigma >= 1:
            fit, fraction, drift, shift, support, available = phase_fit(p.trace.phasors, table.raw)
            if p.trace.spectrum is not None:
                wide, panel = broad_fit(p.trace.spectrum, table.raw, drift, shift, available-support.max())
                fit = .30*fit+.70*wide
            # A large phase break can spoil global coherence for every
            # candidate. In that case rely more on local frequency changes.
            loss_per_second = (available-support.max())/p.trace.seconds
            # A very large *increase* over self-fit is also suspicious.
            # It indicates that the phase trajectory itself was unreliable.
            fraction /= max(1., loss_per_second/.8, -loss_per_second/1.2)
            carrier = (fraction, drift, shift, support, available)
            phase_delta = fraction*fit
            score = (1-fraction)*score+phase_delta
        elif table.raw is not None and (p.trace.phasors is not None or
                                        p.trace.optical is not None and p.sigma < 1):
            fine, fine_shift = fine_audio_fit(p, table.raw)
            if table.detail is not None:
                # Refine only uninterrupted sequences. A missing half
                # keeps that entire comparison at its original precision.
                subsecond = np.all(table.detail!=0,axis=1)
                if subsecond.any():
                    raw = halves.decode(table.raw[subsecond],table.detail[subsecond])
                    fine[subsecond],fine_shift[subsecond] = fine_audio_fit(p,raw,rate=2)
            score = .85*fine+.15*score
    order = np.argsort(-score)
    peak = order[0]
    # Adjacent alignments of one event do not count as separate evidence.
    separate = []
    for idx in order:
        if all(lookup[idx] != lookup[k] or abs(table.starts[idx]-table.starts[k]) > 10 for k in separate):
            separate.append(idx)
            if len(separate) == 40:
                break
    q, v = p.values, table.refs[peak].astype('d')
    if p.rate < 1:
        def distance(u):
            if p.trace.relative:
                return -corr(u, v)
            e = u-v
            return e.var()+p.anchor*e.mean()**2+np.diff(e)@np.diff(e)/len(e)
        q = min((q, *p.variants), key=distance)
    if fine_shift is not None:
        # Compare the same physical time in both curves for fit checks
        # and plotting. Retain the original UTC one-second search lattice.
        center = np.arange(p.trim, p.trim+len(q))*10+(5 if p.trace.kind == 'video' else 4.5)-10*fine_shift[peak]
        q = np.interp(center, np.arange(len(p.trace.y)), p.trace.y)
    u = q - q.mean()
    w = v - v.mean()
    segments = np.array_split(np.arange(len(q)), 2)
    alt = separate[1] if len(separate) >= 2 else None
    ratio = float(score[peak]-score[alt]) if alt is not None else 0.
    di = np.abs(table.starts-table.starts[peak])
    dt = max(1/p.rate, float(di[(di <= 10) & (score >= score[peak]-.04)].max(initial=0)))
    stats = dict(correlation=corr(q, v), changes=corr(np.diff(q), np.diff(v)),
                 halves=[corr(q[a], v[a]) for a in segments],
                 bias=float((q-v).mean()), fit=float(np.std(q-v)),
                 variation=float(np.std(q)), ref_variation=float(np.std(v)),
                 gain=float((u @ w)/max(1.e-10, u @ u)), separation=ratio,
                 top=float(table.scores[peak]), log_score=float(score[peak]),
                 runner=float(table.scores[alt]) if alt is not None else None,
                 tail_gap=float(score[peak]-score[separate[min(19, len(separate)-1)]]),
                 distinct=len(separate), alignment_spread=dt)
    if p.trace.phase_path is not None and p.rate == 1:
        stats.update(phase_check(p, table.refs, peak, (lookup != lookup[peak]) | (di > 10)))
        # A long ramp can dominate both frequency and nominal correlation.
        # Test how much of the shorter fluctuations survives after removing
        # the slow part of each trajectory, on the same measurement lattice.
        qp = q-ndi.gaussian_filter1d(q,3.)
        vp = v-ndi.gaussian_filter1d(v,3.)
        stats.update(fluctuations=corr(qp,vp), fluctuation_error=float((qp-vp).std()))
    if phase_delta is not None and alt is not None:
        stats['phase_margin'] = float(phase_delta[peak]-phase_delta[alt])
        stats['frequency_margin'] = float(np.log(max(.001, -table.scores[alt])/max(.001, -table.scores[peak])))
    if carrier is not None:
        fraction, drift, shift, power, available = carrier
        stats.update(phase_weight=float(fraction), clock_bias_mhz=float(drift[peak]),
                     phase_shift_s=float(shift[peak]), phase_loss=float(available-power[peak]),
                     phase_support=float(power[peak]), phase_deficit=float(power.max()-power[peak]))
        if panel is not None and alt is not None:
            stats.update(overtone_margin=float(panel[peak]-panel[alt]),
                         overtone_deficit=float(panel.max()-panel[peak]))
            stats.update(carrier_match.confirm(table,lookup,peak,stats))
            if p.rate==1 and 60<=p.trace.seconds<=carrier_match.WIDE_LIMIT and len(separate)>=20:
                # The phase fit can reorder the frequency shortlist. Check
                # the global alternatives by frequency alone, not just the
                # runner-up after reranking with the same microphone.
                near = (lookup==lookup[peak]) & (di<=2)
                far = (lookup!=lookup[peak]) | (di>10)
                loss = max(.001, float(-table.scores[near].max()))
                rivals = np.partition(-table.scores[far],9)
                mass, rest, _, lines = line_support(p.trace.spectrum)
                stats.update(initial_gap=float(np.log(max(.001,rivals[:10].min())/loss)),
                             initial_tail=float(np.log(max(.001,rivals[9])/loss)),
                             carrier_energy=mass, secondary_energy=rest, strong_orders=lines)
                stats.update(carrier_match.wide_confirm(table,lookup,peak,stats,power,panel))
    if optical_shift is not None:
        stats['local_fit_shift_s'] = float(optical_shift[peak]/p.rate)
    if spatial is not None:
        far = (lookup != lookup[peak]) | (di > 10)
        for key, values in spatial.items():
            stats[key+'_support'] = float(values[peak])
            stats[key+'_margin'] = float(values[peak]-values[far].max(initial=values[peak]-100.))
    if p.trace.relative and panel is not None and alt is not None:
        stats.update(harmonic_margin=float(panel[peak]-panel[alt]),
                     harmonic_deficit=float(panel.max()-panel[peak]))
    if fine_shift is not None:
        stats['local_fit_shift_s'] = float(fine_shift[peak])
        if subsecond is not None and subsecond[peak]:
            stats['alignment_step_s'] = .5
            if (p.trace.kind=='audio' and 10<=p.trace.seconds<=24 and p.rate==1
                    and getattr(p.trace,'rapid',None) is not None
                    and stats['separation']>=1.35 and stats['tail_gap']>=1.95):
                stats.update(rapid_check(table,lookup,peak,fine,fine_shift,subsecond))
        if p.rate == 1 and p.trace.kind == 'audio' and 10 <= p.trace.seconds <= 60:
            stats.update(carrier_checks(table.raw[peak],table.count,q,v))
        elif p.rate == 1 and p.trace.seconds <= 24:
            stats['shape_budget'] = shape_budget(table.raw[peak], table.count)
    return dict(start=float(table.starts[peak]), grid=str(lookup[peak]), count=table.count, stats=stats,
                query=q, reference=v, plan=p,
                alternatives=[(str(lookup[k]), float(table.starts[k]), float(score[peak]-score[k]))
                              for k in separate[1:4]])
