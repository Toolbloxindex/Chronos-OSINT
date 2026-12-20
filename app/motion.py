"""Moving-camera phase estimation from local brightness measurements.

The temporal network sees lagged phase correlations at four observations
per second. Input brightness is decoded on this computer. The fixed network
weights were trained on generated waveforms and have no calendar inputs.
"""
from functools import lru_cache
import hashlib
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.special import expit

import clockfit
from traces import Trace, rounded

MODEL = Path(__file__).resolve().parents[1]/'models'/'motion.npz'
CHECKSUM = '24d6963901c49f4c828988b535d0cd8a15391d3c1538bbeac6194c193275e21f'

RATES = (1, 2, 4, 8, 16, 32, 16, 8, 4, 2, 1)
LAGS = (1, 2, 3, 4, 5, 6, 8, 10, 13, 16, 20)


def mobile_features(z):
    """Same-cell and normalized spatial phase correlations at 11 lags."""
    nt = len(z)
    level=abs(z)
    norm=np.maximum(np.sqrt((level**2).mean(1)),1.e-6)
    w=z/norm[:,None]
    small=w/(.24+abs(w))
    small=small/np.maximum(np.sqrt((abs(small)**2).mean(1)),1.e-6)[:,None]
    mean=w.mean(1)
    trimmed=small.mean(1)
    ph=mean/(.12+abs(mean))
    robust=trimmed/(.08+abs(trimmed))
    cols=[]
    for k in LAGS:
        d=2*k
        prod=(w[d:]*w[:-d].conj()).mean(1)
        direct=ph[d:]*ph[:-d].conj()
        other=robust[d:]*robust[:-d].conj()
        for v in (prod,direct,other):
            col=np.zeros(nt,dtype='F')
            if d<nt:
                col[k:-k]=v
            cols.extend((col.real,col.imag))
    x=np.log(norm)
    moment=abs(small).mean(1)
    together=mean*trimmed.conj()
    cols.extend((abs(mean),abs(trimmed),moment,level.mean(1)/norm,
                 (x-x.mean()).clip(-4.,4.)*.5,together.real))
    return np.stack(cols,axis=1).astype('f')


@lru_cache(maxsize=1)
def weights():
    if hashlib.sha256(MODEL.read_bytes()).hexdigest() != CHECKSUM:
        raise ValueError('The moving camera model failed its integrity check.')
    with np.load(MODEL, allow_pickle=False) as data:
        return {key:data[key] for key in data.files}


def infer(x):
    w=weights()
    def linear(x,prefix,d=0):
        kernel=w[prefix+'.weight']
        bias=w[prefix+'.bias']
        y=x@kernel[:,:,int(d>0)].T+bias
        if d and len(y)>d:
            y[d:]+=x[:-d]@kernel[:,:,0].T
            y[:-d]+=x[d:]@kernel[:,:,2].T
        return y
    def silu(x):return x*expit(x)
    h=silu(linear(x,'start'))
    for i,d in enumerate(RATES):
        x=silu(linear(h,f'blocks.{i}.filter',d))
        h+=.5*linear(x,f'blocks.{i}.mix')
    return linear(h,'read')


def ensemble(z,count=4):
    x=mobile_features(z)
    out=[]
    for reverse,negate in [(False,False),(False,True),(True,False),(True,True)][:count]:
        y=x[::-1].copy() if reverse else x.copy()
        if reverse!=negate:y[:,1:6*len(LAGS):2]*=-1.
        v=infer(y)
        if reverse:v=v[::-1].copy()
        if reverse!=negate:v[:,:2]*=-1.
        out.append(v)
    out=np.stack(out)
    freq=out[:,:,:2]*40.
    sigma=8*np.exp(out[:,:,2].clip(-3.3,2.))
    return freq.mean(0),np.sqrt(np.mean(sigma**2,axis=0)+freq[:,:,0].var(0))


def sufficient_movement(m, rate):
    """Use only the brightness grid to detect substantial scene changes."""
    view = m[::max(1, round(2*rate)), ::4, ::2].astype(float)/256
    if len(view) < 6:
        return False
    return (np.median(abs(np.diff(view, axis=0))) > 9. and
            np.median(view.std(axis=0)) > 18.)


def rotation(h, k):
    return np.exp(-2j*np.pi*((np.arange(h)+.5)/h)*k)


def cells(m, pts, coarse, rate, times):
    """Choose one orientation by energy in slowly rotating spatial modes."""
    ix = np.clip(np.searchsorted(pts, times), 1, len(pts)-1)
    w = ((times-pts[ix-1])/(pts[ix]-pts[ix-1]))[:, None, None].astype('f')
    mix = np.exp(-200j*np.pi*coarse).astype('F')[:, None, None]
    bank = np.exp(-2j*np.pi*((np.arange(16)+.5)/16)[:, None]*(np.arange(-30, 31)*.075))
    best = None

    def sample(v):
        return v[ix-1]*(1-w)+v[ix]*w

    def power(v):
        c = np.einsum('tij,tkj->ik', v, v.conj())
        return np.maximum(0., np.sum(bank.conj()*(c.T@bank), axis=0).real)

    for name, a in [('rows', m), ('columns', m.transpose(0, 2, 1))]:
        f = a.reshape(len(m), 16, a.shape[1]//16, 8, a.shape[2]//8).mean((2, 4), dtype='f')/256
        # Reject scene averages before spatial integration.
        raw = f-ndi.gaussian_filter1d(f, 1.3, axis=0)
        z = sample(ndi.gaussian_filter1d(raw*mix, .071*rate, axis=0))
        v = z.astype(complex)/np.maximum(np.linalg.norm(z, axis=(1, 2)), .0001)[:, None, None]
        low = ndi.gaussian_filter1d(v, 4, axis=0)
        strength = float(np.max(power(low)/np.maximum(power(v-low), 1.e-10)))
        if best is None or strength > best[0]:
            bg = sample(ndi.gaussian_filter1d(f, .10*rate, axis=0))
            best = strength, name, z, bg
    return best


def pitch(z):
    """Sub-bin estimate of phase advance along the scan axis."""
    n, h, _ = z.shape
    d = np.sqrt(np.maximum(.00001, (abs(z)**2).mean((1, 2))))
    u = z/d[:, None, None]
    u = (u/(np.maximum(.00001, abs(u))+.4)).mean(2)
    a = u.T.conj()@u
    k = np.linspace(-2.2, 2.2, 181)
    bank = np.exp(-2j*np.pi*(np.arange(h)[:, None]+.5)/h*k)
    power = np.sum((a@bank)*bank.conj(), axis=0).real
    return float(k[power.argmax()])


def scan_support(z, k):
    """Fraction of the clip supporting a consistent spatial advance.

    Frame-wide changes can be auto-exposure or motion. Re-estimate
    phase advance in each rolling ten-second window, advancing one
    second to minimize sensitivity to arbitrary cut points. Overlap
    measures temporal coverage and never adds independent votes.
    """
    if len(z) < 100 or not k:
        return 0.
    windows = range(0, len(z)-99, 10)
    return float(np.mean([np.sign(k)*pitch(z[j:j+100]) >= .10 for j in windows]))


def shutter(z, bg, k):
    """Test a constrained model of exposure-dependent phase shift.

    Integration of a sinusoidal lamp over exposure time e multiplies
    the modulation by sinc(f e) and shifts its phase by pi f e. Estimate
    the modulation level relative to scene intensity, and correct only
    when faster fluctuations fit the same relationship. The absolute
    brightness scale is unknown. Use only the principal sinc lobe.
    """
    s = ndi.gaussian_filter1d(z, 1.7, axis=0)*rotation(16, k)[:, None]
    b = ndi.gaussian_filter1d(bg.clip(10., 245.), 1.7, axis=0)
    p = s.mean((1, 2))
    env = np.maximum(abs(p), 1.e-5)
    energy = np.sqrt(np.mean(abs(s)**2, axis=(1, 2)))
    coh = (abs(p)/np.maximum(energy, 1.e-5)).clip(0, 1)
    w = coh**3
    w[:22] = 0
    w[-22:] = 0
    trust = float(np.mean(coh))
    if w.sum() < .001:
        return z, trust, None
    gain = env/b.mean((1, 2))
    scale = np.percentile(gain, 98.)
    if scale < 1.e-6:
        return z, trust, None

    def fast(x):
        return x-ndi.gaussian_filter1d(x, 16., axis=0)

    vel = fast(np.unwrap(np.angle(p)))
    x = fast(np.log(gain))
    v = w.copy()
    for _ in range(4):
        slope = (x*v)@vel/(1.01*((x*v)@x)+1.e-8)
        err = vel-slope*x
        level = np.median(abs(err[w > .1*np.median(w)]))/.67449
        v = w/np.sqrt(1.+(err/(2.*level+1.e-6))**2)
    fit = 1.-(v@err**2)/max(1.e-8, v@vel**2)
    if slope >= -.20 or fit <= .08:
        return z, trust, None
    table = np.arange(1024)/1023.
    a = gain[:, None].clip(0., scale)*np.linspace(.18, 1., 61)/scale
    phases = np.pi*np.interp(a, np.sinc(table)[::-1], table[::-1])
    residual = vel[:, None]-fast(phases)
    unit = 2.*max(.005, np.median(abs(vel)))
    loss = np.average(np.log1p((residual/unit)**2), axis=0, weights=w)
    best = int(np.argmin(loss))
    support = 1-loss[best]/max(1.e-8, np.average(np.log1p((vel/unit)**2), weights=w))
    if support <= .05:
        return z, trust, None
    phase = phases[:, best]
    return z*np.exp(-1j*(phase-phase.mean()))[:, None, None], trust, float(support)


def reduce_cells(z, k):
    """Four time samples per second on a spatial grid of eight by four."""
    m, r, c = z.shape
    z = ndi.gaussian_filter1d(z*rotation(r, k)[:, None], .55, axis=0)
    ts = np.arange(m//10*4)*2.5+1.25
    i = ts.astype(int)
    f = (ts-i)[:, None, None]
    a = z[i]*(1-f)+z[(i+1).clip(0, m-1)]*f
    return a.reshape(len(a), 8, r//8, 4, c//4).mean(axis=(2, 4)).reshape(len(a), -1)


def estimate(m, pts, te, rate, residual, times, base):
    """Return one motion estimate or defer to the ordinary phase method."""
    n = len(times)//10
    if not (54 <= n <= 200 and 21. <= rate <= 65. and abs(base['alias_hz']) >= 2.1):
        return None
    if not MODEL.is_file() or not sufficient_movement(m, rate):
        return None
    fitted = clockfit.fit(pts, rate, residual)
    coarse, fine = fitted if fitted is not None else (te, te)
    snr, axis, z, bg = cells(m, pts, coarse, rate, times)
    if snr < .65:
        return None
    if fitted is not None:
        z = z*np.exp(200j*np.pi*np.interp(times, pts, coarse-fine))[:, None, None]
    k = pitch(z)
    z, coherence, exposure = shutter(z, bg, k)
    if coherence < .19:
        return None
    # Compare power inside and outside the carrier band. Normalize for
    # local intensity changes before looking for a single persistent line.
    v = z.mean(2)@rotation(16, k)/16
    v /= np.sqrt(np.maximum(ndi.gaussian_filter1d(abs(v)**2, 4), 1.e-7))
    ps = abs(np.fft.fft(v))**2
    f = abs(np.fft.fftfreq(len(v), .1))
    db = float(10*np.log10((1.e-9+ps[f < .16].mean())/(1.e-9+ps[(f > .35) & (f < 1.9)].mean())))
    if db < 7:
        return None
    freq, sd = ensemble(reduce_cells(z, k))
    dt = np.arange(len(freq))*.25+.125
    y = np.interp(times, dt, freq[:, 0])
    uncertainty = float(np.median(sd))
    if uncertainty > 10 or y.std() < .85 or y.std() > 87 or abs(y.mean()) > 185:
        return None
    locked = abs(np.mean(v*np.exp(-2j*np.pi*.0002*np.cumsum(y))))/max(1.e-7, np.mean(abs(v)))
    quality = np.clip((db-4.)/13., 0, 1)*min(1., coherence*2.7)*min(1., 6./uncertainty)
    info = dict(base, method='Motion-aware light tracking', moving=True,
                coherence=rounded(coherence, 4), scan_axis=axis, db=rounded(db),
                spatial_bin=rounded(k, 3), clock_refined=fitted is not None,
                scan_support=rounded(scan_support(z, k), 4),
                phase_lock=rounded(locked, 4), uncertainty_mhz=rounded(uncertainty, 3))
    if exposure is not None:
        info['exposure_fit'] = rounded(exposure, 4)
    profile = (1./(1.+np.interp(times, dt, sd)/5.)).reshape(n, 10).mean(1)
    import motion_match
    rotations = motion_match.observe(m,fine,z,info)
    return Trace('video', y, info, profile, quality, sigma=1.6, phase_path=phase_path(z),
                 rotations=rotations,
                 notes=['A moving scene adds uncertainty to the light measurement.'])


def phase_path(z):
    """Second measurement of frequency, using same-cell phase differences.

    For a 100 Hz lamp, rotation in d seconds at deviation f mHz is
    4*pi*d*f/1000 radians. Evaluate those rotations over a set of lags
    and a frequency lattice. Forward/backward smoothing marginalizes
    over plausible changes of frequency. No network outputs are used.
    """
    y = z.reshape(len(z), -1).astype(complex)
    y /= np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1.e-6)
    lags = np.arange(4, 61, 2)
    a = np.zeros((len(lags), len(y)), complex)
    for i, d in enumerate(lags):
        k = d//2
        a[i, k:-k] = np.einsum('ij,ij->i', y[d:], y[:-d].conj())
    damp = np.exp(-.5*(lags/20.)**2)
    density = ndi.gaussian_filter1d(a, 5., axis=1, mode='nearest')[:, 2::5]
    grid = np.arange(-200., 201., 4.)
    phase = np.exp(-4j*np.pi*grid[:, None]*lags[None, :]*1.e-4)
    score = (phase@(density*damp[:, None])).real.T/damp.sum()
    score /= max(float(score.max(1).mean()), 1.e-6)

    # Half-second steps, with a soft frequency bound for weak intervals.
    p = np.exp(np.maximum(-600., 2.*(score-score.max(1, keepdims=True))-.5*(grid/70.)**2*(4./70.)**2))
    link = np.exp(-.5*((grid[:, None]-grid[None, :])/4.)**2)
    link /= link.sum(axis=1, keepdims=True)
    forward, backward = np.empty_like(p), np.empty_like(p)
    forward[0] = p[0]/p[0].sum()
    backward[-1] = 1.
    for j in range(1, len(p)):
        u = (forward[j-1]@link)*p[j]
        v = (p[-j]*backward[-j])@link.T
        forward[j] = u/max(u.sum(), 1.e-100)
        backward[-j-1] = v/max(v.sum(), 1.e-100)
    prob = forward*backward
    prob /= np.maximum(1.e-100, prob.sum(1, keepdims=True))
    mean = prob@grid
    sd = np.sqrt(np.maximum(prob@(grid**2)-mean*mean, 1.e-9))
    return tuple(np.interp(np.arange(len(z)), 2+np.arange(len(prob))*5, r) for r in (mean, sd))
