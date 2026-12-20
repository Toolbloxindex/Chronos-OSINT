"""A second alignment hypothesis for the Nordic grid.

Nearby measurements often share rapid fluctuations as well as a slow
trend. With Finland as the reference a distant station can instead move
in the opposite direction around 0.4 Hz. Compare these candidates at the
measured half seconds. The empirical screening rules are in verdict.py.
Only the aggregate score and a fitted alignment are used. No station name,
date or recording metadata enters the model.
"""
from functools import lru_cache

import numpy as np
from scipy import fft, linalg as la, ndimage as ndi

import halves
import regional
from traces import corr

ALIGN = np.arange(-12,13)
MINIMUM = 30
MAXIMUM = 60


def eligible(plan):
    t = plan.trace
    if (t.relative or plan.rate!=1 or t.quality<.30
            or not MINIMUM<=t.seconds<=MAXIMUM):
        return False
    if t.kind=='audio':
        return t.sigma<1. and t.phasors is not None
    return t.kind=='video' and t.optical is not None


@lru_cache(maxsize=1)
def kernel():
    """Analytic two-station spectrum, in mHz on a half-second lattice.

    Common changes have a steeply falling power spectrum. A second mode
    has opposite signs at the two ends of the grid. The two remaining
    terms allow independent local activity and measurement noise. This
    describes one plausible mode, not a geographical classifier.
    """
    frequency = fft.rfftfreq(8192,d=.5)
    common = .002/(.0095**2+frequency**2)**2
    mode = 2.7*np.exp(-.5*((frequency-.40)/.075)**2)
    a = common+mode+.12/(1+(frequency/.55)**4)+.035
    b = common+.30**2*mode+.50/(1+(frequency/.43)**4)+.007
    c = common-.30*mode
    k = fft.irfft(np.array([a,b,c]),axis=1)
    return k[:,np.arange(-160,161)]


@lru_cache(maxsize=24)
def factors(n, sigma, error):
    """Whiten observed and conditional frequency trajectories."""
    if not MINIMUM<=n<=MAXIMUM or not .4<=sigma<=1.:
        raise ValueError('Unsupported measurement for inter-area comparison.')
    r,q,c = kernel()
    k = np.arange(n*2)
    t = k[4:-4]
    # Sample the observation at the same bandwidth as the sensor
    # estimate. Preserve the measured bandwidth of the reference.
    u = np.arange(-35,36)*.1
    v = np.arange(-7,8)
    taper = np.exp(-.5*(u/sigma)**2)
    h = np.maximum(0.,1.-abs(2*u[None,:]-v[:,None]))@taper
    h /= h.sum()
    a = regional.covariance(k,k,r)+.0001*np.eye(len(k))
    b = regional.covariance(t,t,np.convolve(q,np.convolve(h,h),'same'))+2.7**2
    cross = regional.covariance(k,t,np.convolve(c,h,'same'))
    # Phase noise becomes correlated when we differentiate it.
    d = (.5*np.arange(len(t)))**2/(2*(sigma**2+.15**2))
    b += error**2*la.toeplitz(np.exp(-.5*d)*(1.-d))+.0001*np.eye(len(t))
    pred = la.solve(a,cross,assume_a='pos')
    w,det = regional.whiten(b-cross.T@pred)
    z,ref = regional.whiten(b)
    return t,pred@w.T,w,z,ref-det


def score(trace, raw, detail):
    optical = trace.kind=='video'
    y = trace.optical if optical else trace.y
    sigma = .525 if optical else trace.sigma
    error = .15 if optical else .05
    t,model,w,z,scale = factors(trace.seconds,sigma,error)
    # Audio bins are centred at 50 ms, optical measurements at 0 ms.
    index = 5*t+2+ALIGN[:,None]
    q = (y[index]+y[index+1])*.5 if optical else y[index]
    estimate = halves.decode(raw,detail)@model
    v = q@w.T
    loss = np.sum(estimate**2,axis=1)[:,None]+np.sum(v*v,axis=1)-2*estimate@v.T
    chosen = loss.argmin(1)
    best = np.maximum(loss.min(1),0.)
    # Compare the same observation window under either hypothesis.
    # A shift can discard a difficult edge. Never borrow evidence from
    # that discarded edge or reward unusually energetic boundaries.
    baseline = np.sum((q@z.T)**2,axis=1)
    reference = np.minimum(baseline[chosen],baseline.mean())
    # Discount every timing trial as well as the searched starts below.
    # Nearby offsets overlap, so treating all as distinct is conservative.
    penalty = np.log(len(ALIGN))
    fixed = .5*(reference-best)+scale-penalty
    stable = .5*(len(t)+12)*np.log((reference+12)/(best+12))+scale-penalty
    return stable,fixed,ALIGN[chosen]/10.,best/len(t)


def compare(tab, total):
    """Evaluate the Nordic shortlist against its distinct competitors."""
    p = tab.plan
    if (tab.detail is None or tab.raw is None or not eligible(p)
            or len(tab.scores)<40 or not np.any(tab.detail)):
        return None
    stable,fixed,shift,error = score(p.trace,tab.raw,tab.detail)
    idx = np.argsort(-stable)
    j = idx[0]
    complete = np.all(tab.detail!=0,axis=1)
    if not complete[j] or np.mean(complete)<.80:
        return None
    separate = []
    for i in idx:
        if all(abs(tab.starts[i]-tab.starts[s])>10 for s in separate):
            separate.append(i)
            if len(separate)==40:
                break
    if len(separate)<20:
        return None
    far = abs(tab.starts-tab.starts[j])>10
    s = np.log(max(1,total))
    t = p.trace
    video = t.kind=='video'
    index = 10*(p.trim+np.arange(len(p.values)))+(5 if video else 4.5)+10*shift[j]
    observed = t.y
    if video and p.sigma>=1:
        observed = ndi.gaussian_filter1d(t.optical,10*np.sqrt(p.sigma**2-.525**2),mode='nearest')
    q = np.interp(index,np.arange(len(observed)),observed)
    ref = tab.refs[j].astype(float)
    jq = q-q.mean()
    fields = dict(
        correlation=corr(q,ref),changes=corr(np.diff(q),np.diff(ref)),
        halves=[corr(q[a],ref[a]) for a in np.array_split(np.arange(len(q)),2)],
        bias=float((q-ref).mean()),fit=float((q-ref).std()),variation=float(q.std()),
        ref_variation=float(ref.std()),gain=float(jq@(ref-ref.mean())/max(1.e-10,jq@jq)),
        top=float(tab.scores[j]),runner=float(tab.scores[separate[1]]),
        separation=float(stable[j]-stable[separate[1]]),
        tail_gap=float(stable[j]-stable[separate[19]]),distinct=len(separate),
        log_score=float(stable[j]),alignment_step_s=.5,local_fit_shift_s=float(-shift[j]),
        area_support=float(stable[j]-s),area_fixed=float(fixed[j]-s),
        area_fixed_gap=float(fixed[j]-max(fixed[far])),area_residual=float(error[j]),
        area_rank=int(np.sum(tab.scores[far]>tab.scores[j]))+1)
    return dict(plan=p,start=float(tab.starts[j]),grid='nordic',count=total,
                query=q,reference=ref,stats=fields,
                alternatives=[('nordic',float(tab.starts[i]),float(stable[j]-stable[i]))
                              for i in separate[1:4]])
