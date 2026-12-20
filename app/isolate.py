"""Spatial filtering for a faint, persistent rolling-shutter lamp.

A bright moving subject can mask the timing signal in an average of a
whole row. Normalize the local temporal curvature, then estimate a complex
projection on small image areas. Require the spatial filter learned on
either half of the excerpt to recover a narrow line on the other half.
This stage sees relative frame timing and reduced brightness tiles only.
"""
import numpy as np
from scipy import fft, linalg, ndimage as ndi, sparse

from traces import rounded


def clock(pts, fps):
    ticks = np.r_[0.,np.cumsum(np.maximum(1.,np.rint(np.diff(pts)*fps)))]
    slope, intercept = np.polyfit(ticks,pts,1)
    return ticks*slope+intercept, 1./slope


def curvature(m):
    """High-pass each cell using 11-frame local normalization.

    Tile in time with a margin of six frames so core results are independent
    of the tile boundaries. This also bounds working storage for 60 fps.
    """
    out = np.empty((len(m),512),'f')
    for start in range(0,len(m),512):
        end = min(start+512,len(m))
        a,b = max(start-6,0),min(end+6,len(m))
        x = np.log(np.maximum(m[a:b].astype('f')/256.,8.))
        x = np.pad(x,((1,1),(0,0),(0,0)),mode='reflect')
        d = -.5*np.diff(x,n=2,axis=0)
        scale = np.sqrt(np.maximum(ndi.uniform_filter1d(d*d,11,axis=0),2.e-8))
        z = d[start-a:end-a]/scale[start-a:end-a]
        out[start:end] = z.reshape(len(z),32,2,16,2).mean((2,4)).reshape(len(z),-1)
    return out


def windows(t, n):
    """Tapered 100 Hz measurements at 10 Hz with a shared relative clock."""
    ts = np.arange(n*10)*.1
    width = .095
    edge = round(4*width/np.median(np.diff(t)))
    loc = np.searchsorted(t,ts)[:,None]+np.arange(-edge,edge)
    valid = (loc>=0)&(loc<len(t))
    rows = np.broadcast_to(np.arange(len(ts))[:,None],loc.shape)
    j = loc[valid]
    i = rows[valid]
    w = np.exp(-.5*((t[j]-ts[i])/width)**2)
    w /= np.bincount(i,w,minlength=len(ts))[i].clip(1.e-10)
    mixed = (w*np.exp(-200j*np.pi*t[j])).astype('F')
    return sparse.csr_matrix((mixed,(i,j)),shape=(len(ts),len(t)))


def weight(z):
    """Leading direction of the spatial spectrum after noise equalization.

    The passband has many fewer coefficients than the number of cells.
    Find the singular vector via the smaller temporal Gram matrix.
    """
    spec = fft.fft(z,axis=0)
    f = abs(fft.fftfreq(len(z),.1))
    main = spec[f<.18].astype('D')
    response = np.mean(abs(spec[(f>.40)&(f<2.1)])**2,axis=0)
    power = np.maximum(response,response.mean()*.18+1.e-10)
    a = main.conj().T/power[:,None]
    last = len(main)-1
    _, vec = linalg.eigh(main@a,subset_by_index=[last,last],check_finite=False)
    b = a@vec[:,-1]
    return b/np.linalg.norm(b).clip(1.e-12)


def contrast(p):
    f = abs(fft.fftfreq(len(p),.1))
    a = abs(fft.fft(p))**2
    return float(10*np.log10((a[f<=.16].mean()+1.e-10)/
                             (a[(f>.35)&(f<1.9)].mean()+1.e-10)))


def resolve(z):
    """Reject transients and filters with no out-of-sample support."""
    a,b = np.array_split(z,2)
    left,right = weight(a),weight(b)
    held = min(contrast(b@left),contrast(a@right))
    if held<=13.:
        return None
    u,v = z@left,z@right
    agreement = abs(np.vdot(u,v))/max(1.e-12,np.linalg.norm(u)*np.linalg.norm(v))
    if agreement<.75:
        return None
    w = z@weight(z)
    p10, median = np.quantile(abs(w),[.1,.5])
    fraction = p10/max(median,1.e-12)
    db = contrast(w)
    if db<17. or fraction<.54:
        return None
    phase = np.unwrap(np.angle(ndi.gaussian_filter1d(w,1.5,mode='nearest')))*1000/(4*np.pi)
    delta = (phase-ndi.gaussian_filter1d(phase,2.1))[8:-8]
    noise = np.median(abs(delta))/.67449
    if noise>=1.6:
        return None
    profile = (abs(w)/median).clip(0,1).reshape(-1,10).mean(1)
    stats = dict(db=rounded(db),test_contrast_db=rounded(held),
                 coherence=rounded(agreement,4),floor_ratio=rounded(fraction,4),
                 phase_noise=rounded(noise,4))
    return phase,profile,stats


def recover(m,pts,initial):
    """Offer one replacement measurement before the reference search."""
    n = initial.seconds
    d = initial.info
    # Moving shots require the rolling-shutter pitch and lag checks. A
    # persistent line alone cannot validate a changing exposure or scene.
    if (initial.relative or d.get('moving') or not 15<=n<=180 or not 21.<=d.get('fps',0.)<=65.
            or abs(d.get('alias_hz',0.))<2. or d.get('phase_noise',99.)<.30):
        return None
    a,b = np.searchsorted(pts,[initial.start,initial.start+n])
    if b-a<100 or b-a>11520:
        return None
    t,rate = clock(pts[a:b]-initial.start,d['cadence_hz'])
    if (np.max(abs(t-pts[a:b]+initial.start))>.04 or t[0]>.25
            or t[-1]<n-.15 or np.max(np.diff(t))>.25):
        return None
    obs = resolve(windows(t,n)@curvature(m[a:b]))
    if obs is None:
        return None
    phase, profile, metrics = obs
    if metrics['phase_noise']>.8*d.get('phase_noise',99.):
        return None
    metrics.update(method='Spatially filtered light',line_hz=100,harmonic=2,
                   fps=d['fps'],clock_error_ms=d['clock_error_ms'],cadence_hz=rounded(rate,6),
                   alias_hz=rounded(100-round(100/rate)*rate,7))
    return phase,profile,metrics
