"""Check a microphone proposal against regional fluctuations in Europe.

Two microphones in different rooms, or a microphone and a distant grid
meter, need not have the same rapid frequency changes. Estimate the
expected change in carrier phase over each second conditional on the
meter. Compare the observed changes both to that prediction and to a
recording at a different time. The regional covariance is estimated
solely from simultaneous instrument readings.

The fitted model and its nuisance parameters are approximations. The
scores help compare hypotheses and are not calibrated probabilities.
"""
from functools import lru_cache

import numpy as np
from scipy import linalg as la
from scipy.special import logsumexp

import regional

MIN_SECONDS = 45
MAX_SECONDS = 120
WIDE_LIMIT = 180
NOISE = (.55, 1., 1.9, 3.8, 7.5, 15.)


def observe(trace):
    """Residual carrier angle, linearized about the pre-network trajectory.

    Weight lines by their quadrature noise and limit the leverage of
    transients. The units are millihertz times seconds. Repeated channels
    from one recorder have correlated noise.
    """
    base, z, k, _, _ = trace.spectrum
    amplitude = z.mean(0)
    n = len(base)
    v = (z*np.exp(-1j*np.angle(amplitude))).imag
    residual = abs(z-amplitude)**2
    power = residual.mean(0).clip(.003)
    snr = n*abs(amplitude)**2/power.clip(.004)
    reliable = np.clip(1.-7./snr.clip(.01), 0., 1.)
    reliable /= np.sqrt(max(1, np.count_nonzero(k==k[0])))
    if reliable.sum() < .1:
        return None
    slope = abs(amplitude)*k
    weight = reliable*slope/np.maximum((v*v).mean(0),.002)
    info = weight@slope
    if info <= 0.:
        return None
    noise = info**-.5
    scale = ((v@weight)/info).std()
    if not (.3 <= noise <= 4.5 and .35*noise <= scale <= 1.6*noise):
        return None
    w = 1./(1.+.5*residual/power)
    d = (v*w)@weight / np.maximum(w@(slope*weight),.2*info)
    return np.diff(base+d)[2:-2], noise


@lru_cache(maxsize=24)
def predicted(n, case=1):
    """Conditional mean operator and two covariance matrices in mHz²."""
    if not MIN_SECONDS <= n <= (WIDE_LIMIT if case in (2,3) else MAX_SECONDS):
        raise ValueError('Unsupported phase observation length.')
    # Use one synchronized receiver profile. Compare the change
    # between adjacent phase averages with a smoothed meter trajectory.
    m = regional.profiles()[case]
    k = np.arange(n)
    t = k[2:-3]
    h = np.array([.04,.46,.46,.04])
    a = regional.covariance(k,k,m[0,0])+.035*np.eye(len(k))
    b = regional.covariance(t,t,np.convolve(m[1,1],np.convolve(h,h),'same'))
    b += .02*np.eye(len(t))+2.7**2  # common recorder bias
    # Difference i uses the two phase averages at i and i+1. Its centre
    # is i+1/2. With an even filter, "same" indexes the convolution at
    # i-1/2, so the cross covariance needs the following sample. The
    # autocovariance above uses an odd filter and has no offset.
    cross = regional.covariance(k,t+1,np.convolve(m[0,1],h,'same'))
    operator = la.solve(a,cross,assume_a='pos')
    diff = np.diff(np.eye(len(t)+1),axis=0)
    return operator,b-cross.T@operator,b,diff@diff.T


def evidence(raw, observation, extra, case=1):
    """Fit bounded timing shifts and marginalize over phase noise."""
    obs, noise = observation
    operator,conditional,independent,angles = predicted(raw.shape[1],case)
    samples = raw.astype(float)
    expected = samples@operator
    slope = np.gradient(samples,axis=1)@operator
    adjust = np.eye(len(obs))*extra
    matched, null = [], []
    for s in NOISE:
        cov = s*s*angles+adjust
        w,det = regional.whiten(conditional+cov)
        z,base = regional.whiten(independent+cov)
        residual = (obs-expected)@w.T
        v = slope@w.T
        shift = ((residual*v).sum(1)/((v*v).sum(1)+.1)).clip(-1.6,1.6)
        error = residual-shift[:,None]*v
        penalty = .5*(np.log(s/noise)/.68)**2
        matched.append(-.5*np.sum(error*error,axis=1)-det-penalty)
        null.append(-.5*np.sum((obs@z.T)**2)-base-penalty)
    return logsumexp(np.array(matched),axis=0)-logsumexp(null)


def confirm(table, lookup, peak, stats):
    """The check cannot pick a different recording or benefit another grid.

    Require agreement with both the original measurement covariance and
    a second fit allowing an additional 0.5 mHz independent error. All
    shortlisted regions compete, including the closest distinct times.
    """
    p = table.plan
    t = p.trace
    if (str(lookup[peak]) != 'de' or p.rate != 1 or p.sigma < 1.
            or t.kind != 'audio' or t.spectrum is None or t.relative
            or not MIN_SECONDS <= t.seconds <= MAX_SECONDS
            or t.quality < .50 or table.raw is None or not regional.MODEL.is_file()
            or len(table.scores)<40 or stats['correlation']<.96 or stats['changes']<.65
            or stats['fit']>2. or stats.get('phase_weight',0.)<.30):
        return {}
    obs = observe(t)
    if obs is None:
        return {}
    near = (lookup=='de') & (abs(table.starts-table.starts[peak])<=2.)
    far = (lookup!='de') | (abs(table.starts-table.starts[peak])>10.)
    if not far.any():
        return {}
    support, gap, loss = [], [], []
    for extra in (0., .25):
        score = evidence(table.raw,obs,extra)
        best = score[near].max()
        support.append(best-np.log(max(1,table.count)))
        gap.append(best-score[far].max())
        loss.append(score.max()-best)
    return dict(carrier_support=float(min(support)),carrier_gap=float(min(gap)),
                carrier_deficit=float(max(loss)),carrier_noise=float(obs[1]))


def wide_confirm(table, lookup, peak, stats, power, panel):
    """Test a shared interval under two less correlated receiver profiles.

    Across a large grid, rapid fluctuations at two receivers may differ
    substantially even when the slower changes match. Require both spatial
    models to support the original winner. Each one competes against every
    shortlisted region. The scores use the same microphone, so we take
    their minimum and never multiply evidence from these comparisons.
    """
    p = table.plan
    t = p.trace
    if (str(lookup[peak]) != 'de' or p.rate != 1 or p.sigma < 1.
            or t.kind != 'audio' or t.spectrum is None or t.relative
            or not 60 <= t.seconds <= WIDE_LIMIT or t.quality < .50
            or table.raw is None or not regional.MODEL.is_file()
            or t.info.get('supported_harmonics',0) < 4
            or len(table.scores) < 40 or stats['correlation'] < .96
            or stats['changes'] < .6 or stats['fit'] > 2.
            or stats.get('initial_gap',0.) < .25):
        return {}
    obs = observe(t)
    if obs is None:
        return {}
    near = (lookup=='de') & (abs(table.starts-table.starts[peak]) <= 2.)
    far = (lookup!='de') | (abs(table.starts-table.starts[peak]) > 10.)
    if not far.any():
        return {}
    gaps, support, losses = [], [], []
    for case in (2,3):
        score = evidence(table.raw,obs,.5,case)
        best = score[near].max()
        # Count all eligible starts, with an additional factor of two
        # for the alternative spatial test on the same measurement.
        support.append(best-np.log(max(1,2*table.count)))
        gaps.append(best-score[far].max())
        losses.append(score.max()-best)
    return dict(wide_support=float(min(support)),wide_gap=float(min(gaps)),
                wide_deficit=float(max(losses)),wide_noise=float(obs[1]),
                wide_phase=float(power[near].max()-power[far].max()),
                wide_panel=float(panel[near].max()-panel[far].max()))
