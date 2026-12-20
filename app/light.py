"""ENF from illumination using the decoded frame clock and spatial brightness.

Away from zero alias frequency, jointly demodulate small spatial cells,
learn their coherent direction, and regress motion leakage from the phase.
Near a multiple of the camera rate, estimate band motion using the small
simulation-trained network. Keep the two measurement models separate.
"""
import numpy as np
from scipy import ndimage as ndi
from scipy import fft, linalg

import aperture
import isolate
import motion
from traces import LIGHT_BAND, Trace, WeakSignal, rounded, useful_span, corr, rms

RATES = np.array([12, 15, 20, 24000/1001, 24, 25, 30000/1001, 30, 48, 50,
                  60000/1001, 60, 90, 100, 120, 144, 240])


def clock(t):
    """Estimate a cadence lattice, retaining dropped frames and irregular PTS."""
    dt = np.diff(t)
    fps = RATES[np.argmin(abs(np.median(dt)-1/RATES))]
    if np.mean(dt < .7/fps) > .005:
        fps *= 2
    tick = np.r_[0., np.cumsum(np.maximum(1, np.round(dt*fps)))]
    slope, intercept = np.polyfit(tick, t, 1)
    lin = tick*slope+intercept
    residual = float(np.percentile(abs(lin-t), 99.5))
    if residual < .0017:
        return lin, 1/slope, residual
    return t, fps, residual


def pattern(m, t, rate, carrier, ts):
    """Find a spatial frequency with slow phase at the target carrier.

    Local energy normalization limits domination by one bright moving object.
    Both axes are inspected, including rotated exports.
    """
    mix = np.exp(-2j*np.pi*carrier*t)
    left = np.searchsorted(t, ts-.05)
    right = np.searchsorted(t, ts+.05)
    bins = np.arange(-7, 8)
    f = abs(np.fft.fftfreq(len(ts), .1))
    choices = []
    for axis in (2, 1):
        a = m.mean(axis, dtype='f')/256
        spec = np.fft.fft(a, axis=1)/a.shape[1]
        y = spec[:, bins].astype('D')
        z = y - ndi.gaussian_filter1d(y, .25*rate, axis=0)
        scale = np.sqrt(ndi.gaussian_filter1d(np.abs(z)**2, .35*rate, axis=0))
        z /= np.maximum(np.maximum(scale, np.median(scale, axis=0)*.05), 1.e-6)
        c = np.r_[np.zeros((1, z.shape[1])), np.cumsum(z*mix[:, None], axis=0)]
        w = c[right] - c[left]
        ps = abs(np.fft.fft(w, axis=0))**2
        ratio = (1.e-9+ps[f <= .16].mean(axis=0))/(1.e-9+ps[(f > .35) & (f < 1.9)].mean(axis=0))
        if carrier == 100:
            # At the second harmonic, a 100 mHz excursion shifts the
            # flicker line by 200 mHz. The central band then misses even
            # a clean lamp. Admit a strong displaced peak with a 6 dB
            # penalty, well inside the sidebands used to estimate noise.
            wide = (1.e-9+ps[f <= .44].mean(axis=0))/(1.e-9+ps[(f > .58) & (f < 2.4)].mean(axis=0))
            strongest = f[np.argmax(ps, axis=0)]
            displaced = (strongest > .16) & (strongest <= .44) & (wide >= 100.)
            ratio = np.where(displaced, np.maximum(ratio, .25*wide), ratio)
        snr = 10*np.log10(ratio)
        k = int(np.argmax(snr))
        choices.append((float(snr[k]), axis, int(bins[k])))
    return max(choices)


def cells(m, t, rate, carrier, k, ts, width=.12):
    # Reduce 64x32 tiles to 16x8. Sampling times follow actual decoded PTS.
    b = m.reshape(len(m), 16, m.shape[1]//16, 8, m.shape[2]//8)
    a = b.mean((2, 4), dtype='f').reshape(len(m), -1)/256
    kph = np.exp(-2j*np.pi*k*(np.arange(16)+.5)/16)
    mix = np.exp(-2j*np.pi*carrier*t).astype('F')
    slow = ndi.gaussian_filter1d(a, .08*rate, axis=0)
    a -= slow
    z = a*mix[:, None]
    del a
    ndi.gaussian_filter1d(z, width*rate, axis=0, output=z)
    ix = np.clip(np.searchsorted(t, ts), 1, len(t)-1)
    w = np.clip((ts-t[ix-1])/(t[ix]-t[ix-1]), 0, 1)[:, None]

    def samp(x):
        return x[ix]*w+x[ix-1]*(1-w)
    return samp(z)*np.repeat(kph, 8)[None, :], samp(slow)


def remove_motion(p, bg, sigma=1.0, ridge=.025, num=24):
    """Fit motion on high-pass components with slope-preserving boundaries.

    The absolute mains offset produces a ramp in phase. Reflecting that
    ramp at the ends would leave a large residual, especially in a short
    excerpt. Extrapolate the local trend, then discard the extension.
    No extrapolated sample is compared with the reference.
    """
    x = ndi.gaussian_filter1d(bg, 1, axis=0)
    x -= x.mean(0)
    if np.mean(x*x) < .09:
        return p
    phase = np.unwrap(np.angle(p))
    def highpass(a):
        size = round(30*sigma)
        edge = np.arange(-size, 0).reshape((-1,)+(1,)*(a.ndim-1))
        start = (a[9:16].mean(0)-a[:6].mean(0))/10
        end = (a[-6:].mean(0)-a[-16:-9].mean(0))/10
        before = a[:3].mean(0)+(edge-1)*start
        after = a[-3:].mean(0)-(edge[::-1]-1)*end
        full = np.concatenate((before, a, after))
        return a-ndi.gaussian_filter1d(full, 10*sigma, axis=0, mode='nearest')[size:-size]
    hp, u = highpass(phase), highpass(x)
    mat = u.T @ u
    d, v = np.linalg.eigh(mat)
    if d[-1] < 1.e-9:
        return p
    pc = v[:, -num:]
    coeff = pc @ ((hp @ u @ pc)/(d[-num:]+d[-1]*ridge))
    nuisance = x @ coeff
    nuisance *= np.clip((np.sqrt(np.mean(u*u))-.08)/.25, 0, 1)
    if np.percentile(abs(nuisance), 95) > 1.8:
        # A large correction can subtract real oscillation in moving scenes.
        nuisance *= 1.8/np.percentile(abs(nuisance), 95)
    return p*np.exp(-1j*nuisance)


def short_phase(p, bg, z, mu):
    """Separate camera motion from rapid grid changes on a short exposure.

    Time-varying image brightness and the in-phase amplitude of the lamp
    contain complementary information about motion. The common rotation is
    first removed from each tile so that the amplitude regressor does not
    directly contain the phase being estimated.
    """
    x = ndi.gaussian_filter1d(bg,1,axis=0)
    x -= x.mean(0)
    change = rms(x)
    projection = z*(p.conj()/np.abs(p).clip(1.e-6))[:,None]
    amp = (projection*mu.conj()).real.copy()
    amp -= amp.mean(0)
    features = np.concatenate((x,amp*(change/max(.01,rms(amp)))),axis=1)
    if change < .45 or rms(abs(mu)) < .80:
        corrected = remove_motion(p,features,sigma=.75)
        return np.unwrap(np.angle(corrected))*1000/(4*np.pi)
    # A model with integrated frequency drift plus measurement noise
    # gives a regularized second derivative as its whitening filter.
    # Fit the motion coupling in this domain. A linear phase or a
    # constant offset then has no effect on the fitted coefficients.
    phase = np.unwrap(np.angle(p))*1000/(4*np.pi)
    u = np.diff(np.column_stack((phase,features)),2,axis=0)
    freq = 4*np.sin(np.pi*np.arange(len(u))/(2*len(u)))**2
    w = (1+(2.3**2*freq)**2)**-.5
    white = fft.idct(w[:,None]*fft.dct(u,axis=0,norm='ortho'),axis=0,norm='ortho')
    d, X = white[6:-6,0],white[6:-6,1:]
    gram = X.T@X
    eig, directions = linalg.eigh(gram,driver='evd')
    if eig[-1] < 1.e-10:
        return phase
    coefficient = ((X@directions).T@d)/(eig+.008*eig[-1])
    return phase-features@(directions@coefficient)


def velocity(phase, sigma):
    """Differentiate before smoothing so a linear phase stays linear.

    Frame demodulation sees an incomplete window at either edge. Estimate
    the edge slopes from the nearest complete measurements. This never
    adds observations to the query.
    """
    x = np.gradient(phase)*10
    x[:4] = np.mean(x[4:9])
    x[-4:] = np.mean(x[-9:-4])
    return ndi.gaussian_filter1d(x, 10*sigma, mode='nearest')


def ellipse_phase(rows):
    a = rows-rows.mean(0)
    a -= a.mean(1)[:, None]
    spec = np.fft.rfft(a, axis=1)[:, 1:6]
    z = spec[:, np.argmax(spec.std(0))]
    if z.std() < .00001:
        raise WeakSignal('No changing light bands in the image.')
    xy = np.c_[z.real, z.imag]/z.std()
    x, y = xy.T
    mat = np.c_[x*x, x*y, y*y, x, y]
    a, b, c, d, e = np.linalg.lstsq(mat, np.ones(len(x)), rcond=None)[0]
    A = np.array([[a, b/2], [b/2, c]])
    if np.linalg.eigvalsh(A)[0] > 1.e-7:
        xy = (xy+np.linalg.solve(A, [d, e])/2) @ np.linalg.cholesky(A)
        z = xy[:, 0]+1j*xy[:, 1]
    return np.unwrap(np.angle(z))*1000/(4*np.pi)


def band_geometry(rows, t, ts):
    """Measure rotation of the two dominant spatial illumination modes.

    With a single stable light source, the brightness vector moves along
    an ellipse. Recover its phase only when a plane explains essentially
    all measured variation. The dominant direction of spatial propagation
    resolves the sign ambiguity of the two principal components.
    """
    a = rows.astype('d')
    a -= a.mean(0)
    a -= a.mean(1)[:,None]
    eigen, axes = np.linalg.eigh(a.T @ a)
    if eigen[-2] <= 1.e-7:
        return None
    fraction = float(eigen[-2:].sum()/eigen.sum())
    if fraction < .98:
        return None
    b = a @ axes[:,::-1][:,:2]
    b /= b.std(0)
    x, y = b.T
    system = np.c_[x*x,x*y,y*y,x,y]
    aa, ab, bb, u, v = np.linalg.lstsq(system, np.ones(len(x)), rcond=None)[0]
    metric = np.array([[aa, ab/2], [ab/2, bb]])
    if np.linalg.eigvalsh(metric)[0] < 1.e-7:
        return None
    points = (b+np.linalg.solve(metric,[u,v])/2) @ np.linalg.cholesky(metric)
    z = points[:,0]+1j*points[:,1]
    z /= max(1.e-10,np.mean(abs(z)))
    p = np.c_[z.real,z.imag,np.ones(len(x))]
    coef = np.linalg.lstsq(p,a,rcond=None)[0]
    wave = coef[0]-1j*coef[1]
    power = np.abs(np.fft.fft(wave, n=256))**2
    direction = float(power[1:128].sum()/max(1.e-10,power.sum()))
    if direction < .5:
        z = np.conj(z)
    phase = np.unwrap(np.angle(z))*1000/(4*np.pi)
    arc = np.ptp(phase)/500
    radial = np.std(abs(z))
    confidence = (np.clip((.025-radial)/.020,0.,1.)*np.clip((fraction-.984)/.012,0.,1.)
                  *np.clip((max(direction,1-direction)-.8)/.13,0,1.)
                  *np.clip((arc-.1)/.2,.1,1.))
    if confidence < .05 or not np.isfinite(phase).all():
        return None
    return np.interp(ts,t,phase), float(confidence), float(radial), float(arc)


def steady_rows(m, rate):
    """Regress movement of the scene against within-row texture changes.

    At 25/50 fps, ordinary temporal filtering cannot separate lamp flicker
    and scene changes. In log intensity a proportional lighting change is
    additive. Subtract the row mean to obtain a separate measurement of
    texture motion, then estimate its leakage into the row means using
    only faster variations. Do not fit the slow lamp waveform itself.
    """
    x = np.log(np.maximum(m,6.))
    n,h,w = x.shape
    rows = x.mean(2,dtype='d')
    x -= rows[:,:,None]
    r,c = 16,min(w,16)
    a = x.reshape(n,r,h//r,c,w//c).mean((2,4),dtype='d').reshape(n,-1)
    a -= a.mean(0)
    def changes(v):
        return v-ndi.gaussian_filter1d(v,.17*rate,axis=0)
    u = changes(a)
    cov = u.T @ u
    strength = max(1.e-9,cov.trace()*.00035/60.)
    cov.flat[::len(cov)+1] += strength
    coeff = linalg.solve(cov, u.T @ changes(rows), assume_a='pos', check_finite=False)
    return rows-a@coeff


def corrected_geometry(m, t, rate, ts):
    """Test both scan directions. Use independent halves to check stability."""
    best = None
    for axis,tiles in (('rows',m),('columns',m.transpose(0,2,1))):
        rows = steady_rows(tiles,rate)
        geometry = band_geometry(rows,t,ts)
        if geometry is None:
            continue
        phase,trust,radial,arc = geometry
        if radial>.018 or arc<.28 or trust<.14:
            continue
        def residual(a):
            y = a-a.mean(0)
            return y-y.mean(1,keepdims=True)
        a = residual(rows)
        amplitude = rms(a)*float(tiles.mean())
        if not .25 < amplitude < 70.:
            continue
        left, right = np.split(tiles,2,axis=2)
        first = residual(steady_rows(left,rate))
        second = residual(steady_rows(right,rate))
        coherence = corr(first.ravel(),second.ravel())
        if coherence<.70:
            continue
        eig = np.linalg.eigvalsh(a.T@a).clip(0)
        frac = float(eig[-2:].sum()/eig.sum())
        sense = trust*coherence
        if best is None or sense>best[0]:
            best = (sense,geometry,amplitude,coherence,frac,axis)
    return best


def synchronous(m, t, rate, ts, info):
    # A portrait export may store the rolling-shutter direction across
    # columns. Select one orientation by spatial coherence before matching.
    original = m
    def structure(v):
        x = v-v.mean(0)
        x -= x.mean(1, keepdims=True)
        power = np.linalg.eigvalsh(x.T @ x).clip(0)
        return power[-2:].sum()/x.size
    score = structure(m.mean(2, dtype='f'))
    if structure(m.mean(1, dtype='f')) > 1.6*score:
        m = m.transpose(0, 2, 1)
        info['scan_axis'] = 'columns'
    else:
        info['scan_axis'] = 'rows'
    rows = m.mean(2, dtype='f')/256
    a = rows-rows.mean(0)
    a -= a.mean(1, keepdims=True)
    amplitude = rms(a)
    if amplitude < .004:
        raise WeakSignal('No changing light bands in the image.')
    eig = np.linalg.eigvalsh(a.T @ a).clip(0)
    frac = float(eig[-2:].sum()/max(1.e-7, eig.sum()))
    # Coherence over columns rejects camera pans that happen to be low rank.
    left = m[:, :, :m.shape[2]//2].mean(2, dtype='f')/256
    right = 2*rows-left

    def residual(matrix):
        z = matrix-matrix.mean(0)
        z -= z.mean(1, keepdims=True)
        return z.ravel()
    coherence = corr(residual(left), residual(right))
    # For nearly stationary aliases the camera clock contributes a constant
    # frequency offset. Treat the absolute level as uncertain during matching.
    bias = -500*info['alias_hz']
    geometry = band_geometry(rows, t, ts)
    adjusted = False
    if (info['line_hz']==100 and abs(bias)<=75 and len(ts)<=2400
            and len(m)<=15000 and (geometry is None or coherence<.76 or frac<.992)):
        corrected = corrected_geometry(original.astype('f')/256,t,rate,ts)
        if corrected is not None:
            _,geometry,amplitude,coherence,frac,axis = corrected
            info['scan_axis'] = axis
            adjusted = True
    if geometry is not None:
        phase, trust, radial, arc = geometry
        info.update(band_fit=rounded(trust, 4), radial_noise=rounded(radial, 6),
                    observed_cycles=rounded(arc, 3))
        if adjusted or (info['line_hz']==100 and coherence>.76 and trust>=.46 and radial<.009
                        and frac>=.992 and amplitude>.18 and abs(bias)<=75 and arc>=.21):
            # A stable ellipse fixes the phase scale. Use the same physical
            # comparison as for visibly aliased light. Require a clear
            # signal over adjacent columns as well as a low radial error.
            detail = velocity(phase,.525)+bias
            noise = np.median(abs(phase-ndi.gaussian_filter1d(phase, 2.1))[6:-6])/.67449
            n = len(ts)//10
            fine = n<27 or (n<=60 and noise<.16 and coherence>.90)
            y = detail if fine else velocity(phase,1.6)+bias
            if .55 < y.std() < 95 and abs(y.mean())<260:
                fit = -10*np.log10(max(1.e-9,1.-frac+radial**2))
                info.update(method='Stabilized band motion' if adjusted else 'Calibrated band motion',
                            db=rounded(fit),
                            phase_noise=rounded(noise,4), coherence=rounded(coherence,4),
                            spatial_fraction=rounded(frac,4), amplitude=rounded(amplitude,3))
                quality = min(1.,.5*trust+.5*coherence)
                return Trace('video', y, info, np.full(n,quality), quality,
                             sigma=.525 if fine else 1.6, optical=detail if n<=180 else None)
            if adjusted:
                raise WeakSignal('Light bands move too slowly or erratically to identify this time.')
    ph = ellipse_phase(rows.astype(float))
    alt = ndi.gaussian_filter1d(np.interp(ts, t, ph), 2.8, order=1, mode='nearest')*10
    notes = []
    sigma = .19
    if abs(bias) <= 68 and aperture.WEIGHTS.is_file():
        y = aperture.estimate(rows, t, ts)
        if aperture.WIDE.is_file():
            other = aperture.estimate(rows, t, ts, wide=True)
            # The two models see the same clip and are never counted as
            # two independent observations. Disagreement lowers trust.
            a, b = y[5:-5], other[5:-5]
            agree = .6*corr(a, b)+.4*corr(np.diff(a), np.diff(b))
            info['model_agreement'] = rounded(agree, 4)
            y = .5*(y+other)
            sigma = .165
        if len(y) > 900:
            # A long sequence with a changing scene can leave the training
            # distribution. Prefer geometric phase in that case.
            limit = np.percentile(abs(y), 99.5)
            if limit > 210:
                y = alt.copy()
                sigma = .28
                notes.append('Strong motion. Used the geometric phase estimate.')
        info['method'] = ('Band phase' if notes else
                          'Dual band motion' if 'model_agreement' in info else 'Band motion')
    else:
        y = alt.copy()
        sigma = .28
        info['method'] = 'Band phase'
    if geometry is not None and info['line_hz']==120 and sigma<.2:
        # A low-rank geometric estimate and the learnt model observe the
        # same data. Blend their trajectories before a single search.
        phase, trust, _, _ = geometry
        y += .5*trust*(velocity(phase,.15)-y)
        info['method'] = 'Band motion and geometry'
    y += bias
    agreement = corr(y[5:-5], alt[5:-5])
    info.update(coherence=rounded(coherence, 4), spatial_fraction=rounded(frac, 4),
                amplitude=rounded(amplitude, 3), phase_agreement=rounded(agreement, 3))
    quality = np.clip((frac-.55)/.43, 0, 1)*np.clip((coherence+.1)/.9, 0, 1)
    quality *= min(1., amplitude/.18)
    if coherence < .24 or frac < .76:
        notes.append('Scene motion is hard to separate from illumination.')
    if info.get('model_agreement', 1.) < .4:
        quality *= .25
        notes.append('The two flicker models disagree about the band movement.')
    if abs(bias) > 170:
        notes.append('The flicker rate falls near a sampling ambiguity.')
        quality *= .3
    if y.std() < .55 or y.std() > 130:
        quality *= .3
    return Trace('video', y, info, np.full(len(ts)//10, quality), quality,
                 relative=True, sigma=sigma, notes=notes)


def estimate(m, pts, hz=50, select=True):
    q = initial_measurement(m,pts,hz,select)
    if hz!=50 or not select:
        return q
    try:
        improved = isolate.recover(m,pts,q)
    except (FloatingPointError,np.linalg.LinAlgError):
        return q
    if improved is None:
        return q
    phase, profile, info = improved
    slow = velocity(phase,1.6)
    if not (.55<slow.std()<55 and abs(slow.mean())<180):
        return q
    detail = velocity(phase,.525)
    short = q.seconds<27
    return Trace('video',detail if short else slow,info,profile,
                 min(.98,info['coherence']),sigma=.525 if short else 1.6,
                 start=q.start,notes=q.notes[:] if q.start else [],optical=detail)


def initial_measurement(m, pts, hz=50, select=True):
    if len(pts) < 70 or len(m) != len(pts):
        raise WeakSignal('Too few frames for flicker analysis.')
    if m.shape[1:] != (64, 32) or np.any(np.diff(pts) <= 0):
        raise WeakSignal('Invalid camera sampling geometry.')
    te, rate, residual = clock(pts)
    effective = (len(pts)-1)/(pts[-1]-pts[0])
    if not 10 <= effective <= 250:
        raise WeakSignal('This frame cadence is outside the optical model.')
    n = int(np.floor(pts[-1]+1/effective+.025))
    if n < 8:
        raise WeakSignal('Use at least eight seconds of continuous video.')
    if np.max(np.diff(pts)) > .8 or pts[0] > .8:
        raise WeakSignal('There is a long gap in the camera clock. Try another excerpt.')
    ts = np.arange(n*10)*.1
    carrier = hz*2
    alias = carrier-round(carrier/rate)*rate
    info = dict(fps=rounded(effective, 4), cadence_hz=rounded(rate, 6),
                clock_error_ms=rounded(1000*residual, 3),
                line_hz=int(carrier), harmonic=2, alias_hz=rounded(alias, 7))
    if abs(alias) < .75:
        return synchronous(m, te, rate, ts, info)
    db, axis, k = pattern(m, te, rate, carrier, ts)
    original = m
    if axis == 1:
        m = m.transpose(0, 2, 1)
    z, bg = cells(m, te, rate, carrier, k, ts)
    mu = (z*np.exp(-1j*np.angle(z.mean(1)))[:, None]).mean(0)
    p = z @ np.conj(mu)
    if rms(np.abs(p)) < 1.e-8:
        raise WeakSignal('No changing illumination in this video.')
    compensated = hz == 50 and n <= 30 and db >= 14.
    if compensated:
        phase = short_phase(p, bg, z, mu)
    else:
        phase = np.unwrap(np.angle(remove_motion(p, bg))) * (1000/(4*np.pi))
    y = velocity(phase, 1.6)
    # Relative coherent energy after local demodulation.
    norm = np.linalg.norm(z, axis=1)*np.linalg.norm(mu)
    frac = np.clip(np.abs(p)/np.maximum(norm, 1.e-10), 0, 1)
    profile = (frac**2).reshape(n, 10).mean(1)
    if hz == 50 and select and (residual > .0017 or (db < 25 and np.median(frac) < .85)):
        # Choose one phase measurement before looking at any archive.
        # Leave stationary scenes and clear, regular band traces alone.
        moving = motion.estimate(original, pts, te, rate, residual, ts, info)
        if moving is not None:
            return moving
    if select:
        a, b = useful_span(profile)
        if a or b < n:
            keep = (pts >= a) & (pts < b)
            part = estimate(m[keep] if axis == 2 else m[keep].transpose(0, 2, 1),
                            pts[keep]-a, hz, select=False)
            part.start = a
            part.notes.append(f'Used {a}–{b} s, where the light bands were most continuous.')
            return part
    coherence = float(np.median(frac))
    hp = (phase-ndi.gaussian_filter1d(phase, 2.1))[6:-6]
    noise = float(np.median(abs(hp))/.67449)
    info.update(method='Motion-corrected phase', db=rounded(db),
                spatial_bin=k, scan_axis='rows' if axis == 2 else 'columns',
                coherence=rounded(coherence, 4), phase_noise=rounded(noise, 4))
    if compensated:
        info['amplitude_compensation'] = True
    quality = np.clip((db-2)/18, 0, 1)*.7+min(1., coherence*1.6)*.3
    notes = []
    if db < 7 or coherence < .18:
        notes.append('Light flicker is faint or masked by movement.')
    if y.std() < .55 or y.std() > 95 or abs(y.mean()) > 260:
        quality *= .25
    sigma = 1.6
    detail = None
    rapid = None
    if hz == 60 and db >= 19 and coherence >= .80 and noise <= 1.8:
        # Preserve the ordinary trajectory for whole-second references
        # and for comparing with sound. Use the finer observation only
        # when the reference actually contains subsecond measurements.
        rapid = velocity(phase, LIGHT_BAND)
    if hz == 50 and db >= 14 and coherence > .55 and noise < 1.8 and n <= 180:
        detail = velocity(phase, .525)
        if n < 27:
            sigma = .525
            y = detail
            info['method'] = 'Fine illumination phase'
        else:
            info['method'] = 'Multiscale illumination phase'
    return Trace('video', y, info, profile, quality, sigma=sigma, notes=notes,
                 optical=detail, rapid=rapid)
