"""Coherent multi-harmonic estimation from ordinary audio.

Each channel is demodulated at exact multiples of the nominal frequency.
Fit a common, slowly changing grid frequency. A Viterbi pass initializes
phase unwrapping, followed by robust joint phase refinement. The smoothing
step is a pentadiagonal solve, linear in the duration of the clip.
"""
import numpy as np
from scipy import fft, ndimage as ndi, signal
from scipy.linalg import solveh_banded

import acoustic
from capture import FS
from traces import Trace, WeakSignal, rounded, useful_span


def phasors(audio, hz, high=16, with_carrier=False):
    x = np.asarray(audio).reshape(len(audio), -1)
    w = FS//10
    seq = x[:len(x)//w*w].reshape(-1, w, x.shape[1])
    hs = np.arange(1, high+1)
    h = np.repeat(hs, x.shape[1])
    if high*hz >= FS/2:
        raise ValueError('Harmonic band exceeds the audio sample rate.')
    # Keep memory bounded on long, multichannel files.
    a = np.empty((len(seq), len(h)), dtype='D')
    total = np.zeros(x.shape[1])
    for i in range(0, len(seq), 500):
        packet = seq[i:i+500].astype('d')
        a[i:i+len(packet)] = fft.rfft(packet, axis=1)[:, hs*hz//10, :].reshape(len(packet), -1)
        if with_carrier:
            total += np.einsum('ijk,ijk->k', packet, packet)
    power = np.abs(a)
    rms = np.maximum(np.median(power, axis=0), 1.e-10)
    r = ndi.median_filter(power, size=(21, 1))
    # Limit transients relative to the local noise instead of throwing away
    # low-amplitude portions or flattening all frequency bins.
    v = a / np.maximum(np.maximum(r, power/2), rms*.035)
    if with_carrier:
        # Measure line power *before* local normalization. Spectral leakage
        # from a single loud tone can look like several independent lines.
        n = min(16, high)*x.shape[1]
        energy = 2*np.sum(power[:, :n]**2, axis=0)
        energy /= np.tile((w*total).clip(1.e-24), min(16, high))
        j = int(energy.argmax())
        return v, h, (j, float(energy[j]), a[:, j]/rms[j])
    return v, h


def direct_carrier(observation, harmonic, energy):
    """Track one unusually clear, unbroken tone by its unwrapped phase.

    Reject dropouts or phase discontinuities. Diffuse or time-varying
    sounds are better handled by the robust multi-harmonic tracker.
    """
    if energy < .2 or np.min(abs(observation)) < .25:
        return None
    phase = np.unwrap(np.angle(observation))
    step = np.diff(phase)
    if abs(step-np.median(step)).max() > .38:
        return None
    k = harmonic*2*np.pi/1000
    noise = np.median(abs(np.diff(step)))/(.67449*np.sqrt(60)*k)
    if noise > 1.65:
        return None
    sigma = .56 if noise < .35 else .85
    y = ndi.gaussian_filter1d(np.gradient(phase)*10/k, sigma*10, mode='nearest')
    if abs(y).max() > 270:
        return None
    return y, sigma, float(noise)


RAPID_SIGMA = .275


def fast_carrier(observation,harmonic,noise):
    """Preserve faster changes on clear, continuous tones for a second fit."""
    if not 100<=len(observation)<=240 or noise>.10:
        return None
    phase = np.unwrap(np.angle(observation))*1000/(2*np.pi*harmonic)
    return ndi.gaussian_filter1d(np.gradient(phase)*10,10*RAPID_SIGMA,mode='nearest')


def rank_lines(v, h, hz=50):
    f = np.abs(np.fft.fftfreq(len(v), .1)[:, None])
    spectrum = np.abs(fft.fft(v, axis=0))**2

    def ratio(near, far):
        a = (spectrum*near).sum(0) / np.maximum(1, near.sum(0))
        b = (spectrum*far).sum(0) / np.maximum(1, far.sum(0))
        return a/np.maximum(b, 1.e-14)

    narrow = ratio(f < .08+.075*h, (f > .5+.09*h) & (f < 3.))
    # A wider capture range for grids with appreciable load excursions.
    wide = ratio(f < .06+.185*h, (f > .42+.21*h) & (f < 4.65))
    strength = np.maximum(narrow, wide*.32) if hz == 50 else narrow
    db = 10*np.log10(np.maximum(strength, 1.e-9))
    close = f < .1+.05*h
    pool = ratio(close, (f > .5+.12*h) & (f <= 4.2))
    snr = (np.maximum(pool-1, 0) * close.sum(0)/len(v)).clip(1.e-5, 1000)
    bump = np.where(h == 2, 3, np.where(h == 4, 2, np.where((h <= 10) & (h%2 == 0), 1, 0)))
    order = np.argsort(-(db+bump))
    return db, snr, order


def track(v, h, snr):
    f = np.arange(-220., 221., 2.)
    n = len(v)
    length = (n-1)//10+1
    score = np.zeros((length, len(f)))
    for j in range(len(h)):
        width = np.clip(6.7/h[j]**.55, 1.3, 6)
        k = int(np.ceil(25*width))
        zoom = 2048
        bins = np.rint(f*h[j]*zoom/1.e4).astype('i') % zoom
        window = np.exp(-.5*(np.arange(-k, k+1)/(10*width))**2)
        mat = np.lib.stride_tricks.sliding_window_view(np.pad(v[:, j], k), len(window))[::10]
        scale = np.maximum((np.abs(mat) > 1.e-12) @ (window*window), 1.e-5)
        spec = fft.fft(mat*window[None, :], zoom, axis=1)
        power = np.abs(spec[:, bins])**2 / scale[:, None] / max(.1, np.mean(abs(v[:, j])**2))
        score += power * min(1., (snr[j]*90)**.85)
    score -= np.max(score, axis=1, keepdims=True)
    band = np.arange(-10, 11)
    pp = (band*2/4.5)**2/2
    prev = -.5*(f/90)**2
    back = []
    for row in score:
        choices = np.lib.stride_tricks.sliding_window_view(np.pad(prev, 10, constant_values=-1.e9), 21)
        choices = choices - pp[None, :]
        step = np.argmax(choices, axis=1)
        prev = np.max(choices, axis=1) + row
        back.append(step-10)
    j = prev.argmax()
    p = []
    for step in back[::-1]:
        p.append(f[j])
        j += step[j]
    return np.array(p[::-1])


def smooth(z, weights, lam):
    n = len(z)
    d = np.zeros((3, n))
    d[0] = weights
    d[0, :-2] += lam
    d[0, 1:-1] += 4*lam
    d[0, 2:] += lam
    d[1, :-2] -= 2*lam
    d[1, 1:-1] -= 2*lam
    d[2, :-2] += lam
    return solveh_banded(d, z*weights, lower=True, check_finite=False)


def blur(z, sigma):
    # Reflect sampling at the edges, including when sigma exceeds n/4.
    if sigma <= 36:
        return ndi.gaussian_filter1d(z, sigma, axis=0)
    k = int(sigma*4+.5)
    w = np.exp(-.5*(np.arange(-k, k+1)/sigma)**2)
    a = np.pad(z, ((k, k), (0, 0)), mode='symmetric')
    return signal.fftconvolve(a, (w/w.sum())[:, None], mode='valid', axes=0)


def refine(v, h, snr, q, volatility=3.):
    n = len(v)
    t = np.arange(n)*.1
    u = np.interp(t, np.arange(len(q)), q)
    p = np.cumsum(u)*.1 - u*.05
    k = h*2*np.pi/1000
    var = np.clip(snr, .001, 40)
    mag = np.clip((1+var)/(np.mean(abs(v)**2, axis=0)+1.e-4), .15, 30)
    for span in (8, 18, 40, 80, 150):
        z = v*np.exp(-1j*p[:, None]*k)
        mu = blur(z, min(span*10, n/2))
        obs = z*np.conj(mu)
        norm = np.maximum(.02, np.abs(mu))
        information = np.minimum(norm, 1)**2 * k*k * mag
        weights = information.sum(axis=1).clip(1.e-10)
        e = (obs.imag*k*mag).sum(axis=1)/weights
        y = p + np.clip(e, -180, 180)
        p = smooth(y, weights, 1000/(volatility**2))
    residual = v*np.exp(-1j*p[:, None]*k)
    return np.gradient(p)*10, residual, weights


def evidence(v, residual):
    """Local coherent fraction, corrected for averaging of uncorrelated noise."""
    mean = blur(residual, 31)
    power = blur(np.abs(v)**2, 31)
    score = np.abs(mean)**2 / np.maximum(power, 1.e-8)
    raw = score.max(1).clip(0, 1)
    return raw, np.clip((np.sqrt(raw)-.11)*1.1, 0, 1)


def detail(frequency, residual, h):
    """Recover fast variations when the hum is unusually clean.

    The circular mean of the demodulated carrier gives a phase residual.
    Its velocity, estimated before reintroducing slow common drift, preserves
    fine changes that the noisy-microphone smoother deliberately suppresses.
    """
    k = h*2*np.pi/1000
    mean = residual.mean(0)
    var = np.maximum(0., np.mean(abs(residual)**2, axis=0)-abs(mean)**2)
    weight = (k*np.abs(mean))**2/(var+1.e-5)
    total = max(1.e-8, weight.sum())
    noise = float((1/(20*total))**.5)
    if noise > 1.65:
        return None
    sigma = .56 if noise < .35 else .85
    z = ndi.gaussian_filter1d(residual, 10*sigma, axis=0)
    dz = ndi.gaussian_filter1d(residual, 10*sigma, order=1, mode='nearest', axis=0)*10
    instantaneous = (dz*np.conj(z)).imag/np.maximum(.001, abs(z)**2)
    y = ndi.gaussian_filter1d(frequency, 10*sigma, mode='nearest')+(instantaneous/k) @ weight/total
    if np.percentile(abs(y-frequency), 98) > 18:
        return None
    return y, sigma, noise


def follow_harmonics(audio, hz, y, with_noise=False):
    """Recenter a Hann-windowed spectrum on the initial phase track.

    The 0.2 s windows still advance by 0.1 s. The center phase compensates
    for both the moving FFT bin and the half-window time origin. This keeps
    higher harmonics useful even when their offset from nominal exceeds
    the nominal half-bin width. Only the local phase observations survive.
    """
    x = np.asarray(audio).reshape(len(audio), -1)
    channels = x.shape[1]
    w, n = FS//10, len(y)
    seq = np.pad(x[:n*w], ((w//2, w//2), (0, 0)))
    frames = np.lib.stride_tricks.sliding_window_view(seq, 2*w, axis=0)[::w]
    filt = signal.windows.hann(2*w, sym=False)
    hs = np.arange(1, int(3700/hz)+1)
    a = np.empty((n, channels*len(hs)), dtype='D')
    background = np.empty_like(a.real) if with_noise else None
    step = max(8, 192//channels)
    for i in range(0, n, step):
        tile = frames[i:i+step].transpose(0, 2, 1)*filt[None, :, None]
        f = fft.rfft(tile, 4*w, axis=1)
        m = len(f)
        j = np.rint((hz+y[i:i+m, None]/1000)*hs*.4).astype('i').clip(8, 2*w-8)
        z = f[np.arange(m)[:, None], j, :]
        if with_noise:
            # Sample 10 Hz and 15 Hz to each side, beyond the Hann main
            # lobe. These bins track changing local interference.
            side = sum(abs(f[np.arange(m)[:,None], j+d,:])**2 for d in (-6, -4, 4, 6))/4.
            background[i:i+m] = side.reshape(m, -1)
        rotate = np.exp(1j*np.pi*(j*.5-hs*hz/10))
        a[i:i+m] = (z*rotate[:, :, None]).reshape(m, -1)
    if with_noise:
        return a, background, np.repeat(hs, channels)
    mag = abs(a)
    rms = np.maximum(np.median(mag, axis=0), 1.e-10)
    local = ndi.median_filter(mag, size=(21, 1))
    return a/np.maximum(np.maximum(local, mag/2), rms*.035), np.repeat(hs, channels)


def lock_overtones(y, v, h, seed, wide=True):
    """Revisit weak harmonics after removing the shared phase trajectory.

    The seed resolves phase wrapping. A quiet line can then be detected
    with a long coherent average. Compare with both its total power and
    nearby spectral energy to limit the influence of speech and music.
    High orders enter progressively as the phase estimate improves.
    """
    phase = (np.cumsum(y)-y/2)/10
    f = abs(np.fft.fftfreq(len(y), .1))
    side = (f >= .035) & (f < 1.50)
    channels = int((h == 1).sum())
    max_order = int(h[-1])
    power = np.mean(abs(v)**2, axis=0).clip(1.e-6)
    orders = (24, 38, 56, 74, 74, 74, 74) if wide else (22, 22, 22)
    for order in orders:
        m = min(order, max_order)*channels
        k = h[:m]*2*np.pi/1000
        z = v[:, :m]*np.exp(-1j*phase[:, None]*k)
        amplitude = z.mean(0)
        level = abs(amplitude)**2
        sn = level*len(y)/power[:m]
        ps = abs(fft.fft(z, axis=0))**2/len(y)
        floor = ps[side].mean(0).clip(.01)
        strength = np.minimum(sn*1.35, level*len(y)/floor)
        keep = strength > np.where(h[:m] > 22, 8.+np.log(channels), 6.)
        keep[seed] = True
        priority = k*k*sn/(1+floor)
        priority[seed] *= 10.
        index = np.argsort(-(priority*keep))[:min(16, int(keep.sum()))]
        confidence = np.clip((strength-3)/12, .12, 1.)
        confidence[seed] = np.maximum(confidence[seed], .55)
        noise = np.maximum(power[:m]-level, power[:m]*.05)
        precision = confidence/noise.clip(.002)
        weight = (level*k*k*precision)[index].sum().clip(1.e-9)
        grad = z[:, index] @ (-1j*precision*k*np.conj(amplitude))[index]
        adjusted = phase+np.clip(grad.real/weight, -200, 200)
        phase = smooth(adjusted, np.full(len(phase), weight), 1000/(2.5 if wide else 3.)**2)
    result = np.gradient(phase)*10
    if np.percentile(abs(result-y), 95) > 24 or not np.isfinite(result).all():
        return None
    return result, v[:, index], h[index], weight


def noise_tracking(audio, hz, y, seed):
    """Re-estimate weak carriers under time-varying interference.

    Alternate a robust complex-amplitude fit and a smooth phase fit. Weight
    each tenth of a second by nearby noise and current residual power. Each
    iteration admits higher orders as phase uncertainty falls. The final
    observations for candidate scoring use the microphone spectra, never
    the estimated path as a substitute for an observation.
    """
    a, b, orders = follow_harmonics(audio, hz, y, with_noise=True)
    k = orders*2*np.pi/1000
    phase = (np.cumsum(y)-.5*y)/10
    scale = np.maximum(np.median(abs(a), axis=0), 1.e-6)
    a /= scale
    b /= scale**2
    local = ndi.uniform_filter1d(np.minimum(b, 100.), 6, axis=0)
    background = np.quantile(b, .45, axis=0).clip(.05, 4.)
    local = np.maximum(local, b*.25)
    for step in range(7):
        z = a*np.exp(-1j*phase[:, None]*k)
        if not step:
            amplitude = np.mean(z/np.maximum(np.abs(z), 1.2), axis=0)
        residual = abs(z-amplitude)**2
        floor = .5*(np.median(residual, axis=0).clip(.05, 4.)+background)
        w = 1/(floor[None, :]+.25*local+.5*residual)
        total = w.sum(0)
        amplitude = (w*z).sum(0)/total
        power = abs(amplitude)**2
        scale_noise = (w*w*residual).sum(0)/total
        strength = power*total/scale_noise.clip(.2, 2.)
        trust = np.clip((strength-12.)/15., 0., 1.)
        trust *= np.minimum(1., np.exp((27+15*step-orders)/5.))
        trust[np.argmax(strength*(orders <= 12))] = 1.
        precision = w*trust
        weights = (precision @ (power*k*k)).clip(1.e-10)
        gradient = (precision*z) @ (-1j*k*amplitude.conj())
        adjusted = phase+np.clip(gradient.real/weights, -90., 90.)
        phase = smooth(adjusted, weights, 250.)
    measured = np.gradient(phase)*10
    if not np.all(np.isfinite(measured)) or np.percentile(abs(measured-y), 95)>22.:
        return None
    mag = abs(a)
    v = a/np.maximum(np.maximum(ndi.median_filter(mag, size=(21,1)), mag/2), .035)
    v /= np.maximum(np.sqrt(np.mean(abs(v)**2, axis=0)), 1.e-6)
    selected = np.isin(orders, seed)
    rank = orders**2*strength*(trust+.5*selected*(strength>5))
    rank *= np.where(orders>22, 1., 3.)
    if rank.max()<=0:
        return None
    idx = np.argsort(-rank)[:min(14, int((rank>0).sum()))]
    return measured, v, orders, idx


def distinct_lines(observed):
    """Count coherent frequencies, collapsing duplicate channel copies."""
    if observed is None:
        return 0
    _, z, k, power, _ = observed
    strength = (10*len(z))*abs(z.mean(0))**2/np.maximum(power,1.e-6)
    return int(np.unique(k[strength>16.]).size)


def line_support(spectrum):
    """Coherent energy on distinct orders. Multiple channels count once.

    Divide the squared coherent average by mean power before averaging.
    The scale is the number of short-time samples. These are strength
    measures for comparing fits, not independent observations or p-values.
    """
    if spectrum is None:
        return (0., 0., 0, 0)
    _, z, k, power, _ = spectrum
    channels = int((k == k[0]).sum())
    ratio = (10*len(z))*abs(z.mean(0))**2/np.maximum(power, 1.e-6)
    ratio = ratio.reshape(-1,channels).max(1)
    score = np.maximum(0.,ratio-10.)
    return (float(score.sum()), float(score.sum()-score.max()),
            int((ratio[1:16:2]>16.).sum()), int((ratio[:16]>16.).sum()))


def reacquire(audio, original, v, h, db, snr, order):
    """Try one other pitch before lookup if a steady tone dominates.

    A mechanical or electronic whine can capture the strongest line while
    several quieter harmonics follow a different clock. Exclude that line
    and fit the remaining even orders. Replace the first trajectory only
    when several distinct lines cohere better, even after discounting the
    strongest. Neither proposal has seen a reference.
    """
    n = original.seconds
    level = abs(original.y.mean())
    nearly_fixed = original.y.std()<1.6
    mass, rest, even, _ = line_support(original.spectrum)
    if not nearly_fixed and level<=40. and even>=2:
        return None
    lead = original.info['harmonic']
    take = order[(h[order]%2==0)&(h[order]!=lead)&(db[order]>1.5)][:6]
    hs = h[take]
    if len(np.unique(hs))<2:
        return None
    y, residual, _ = refine(v[:,take], hs, snr[take], track(v[:,take],hs,snr[take]))
    strength, profile = evidence(v[:,take],residual)
    result = noise_tracking(audio,50,y[:n*10],np.unique(hs))
    if result is None:
        return None
    measured, full, orders, idx = result
    if abs(measured.mean())>175 or not 1.6<measured.std()<39:
        return None
    spectrum = confirmation(measured,full,orders)
    energy, other, count, _ = line_support(spectrum)
    if (count < 3 or count <= even or energy < 105. or other < max(50.,1.35*rest)
            or not (nearly_fixed or level>max(40.,2*abs(measured.mean()))
                    or even<2 and (energy>1.3*mass or other>3.*rest))):
        return None
    line = float(db[take].max())
    coherent = float(np.median(strength))
    quality = np.clip((line-1)/11,0,1)**.7*.58 + min(1.,np.sqrt(coherent)*2.4)*.42
    if quality<.38:
        return None
    info = dict(method='Multiline hum recovery', db=rounded(line), coherence=rounded(coherent,4),
                harmonic=int(hs[0]), line_hz=int(50*hs[0]), channels=original.info['channels'],
                excluded_seed_hz=int(50*lead), checked_harmonics=int(orders[-1]),
                supported_harmonics=distinct_lines(spectrum),
                harmonics=np.unique(orders[idx]).astype(int).tolist())
    return Trace('audio',measured,info,profile[:n*10].reshape(n,10).mean(1),quality,
                 phasors=confirmation(measured,full[:,idx],orders[idx]),spectrum=spectrum,
                 notes=[f'A competing tone near {50*lead} Hz was left out of the initial fit.'])


def stable_span(trace):
    """Detect sustained loss of mains hum at either end of a short clip.

    Compare local low-order coherence with the in-phase amplitude across
    the coherent spectrum. Require both to fade before trimming. Changes
    in average volume alone do not count as losing the phase reference.
    No grid record or candidate score is used here.
    """
    n = trace.seconds
    whole = 0,n
    if not 44<=n<=100 or trace.sigma<1 or trace.spectrum is None:
        return whole
    profile = trace.profile
    typical = np.median(profile)
    if typical<.32:
        return whole
    phase,z,k,power,var = trace.spectrum
    center = z.mean(0)
    noise = np.mean(abs(z-center)**2,axis=0).clip(.003)
    signal = abs(center)**2
    ratio = n*signal/noise
    weights = (1.-9./ratio.clip(.01)).clip(0,1)/noise
    scale = weights@signal
    if scale<1.e-6:
        return whole
    coherent = (z@(weights*center.conj())).real/scale
    f = ndi.gaussian_filter1d(coherent,1.5)
    if np.median(f)<.75:
        return whole

    def edge(amplitude,strength,reverse=False):
        if strength[:4].mean()>.55*typical or amplitude[:4].mean()>.45:
            return 0
        ok = (strength>.70*typical) & (amplitude>.66)
        i = int(np.argmax(ok))
        if not 4<=i<=n*.32:
            return 0
        # A quieter stretch may still carry several of the very same
        # tones, locked to the full-clip phase. Preserve that evidence.
        part = slice(n-i,n) if reverse else slice(0,i)
        if distinct_lines((phase[part],z[part],k,power,var))>=2:
            return 0
        # Leave one second between the transition and the new interval.
        return i+1

    a = edge(f,profile)
    b = n-edge(f[::-1],profile[::-1],True)
    return (a,b) if b-a>=max(36,n*.7) else whole


def estimate(audio, hz=50, select=True):
    initial = measure_hum(audio,hz,select)
    if not select or hz!=50 or initial.start or initial.seconds<len(audio)//FS:
        return initial
    a,b = stable_span(initial)
    if a or b<initial.seconds:
        try:
            result = measure_hum(audio[a*FS:b*FS],hz,False)
        except WeakSignal:
            return initial
        result.start = a
        result.info['hum_fade'] = True
        result.notes.append(f'Used {a}–{b} s because the hum faded elsewhere in the clip.')
        return result
    return initial


def measure_hum(audio, hz, select):
    if len(audio) < 8*FS:
        raise WeakSignal('Use at least eight seconds of continuous audio.')
    if np.max(np.abs(audio)) < 1.e-8:
        raise WeakSignal('The audio stream is silent.')
    channels = audio.shape[1] if audio.ndim == 2 else 1
    full_v, full_h, carrier = phasors(audio, hz, 16, True)
    v, h = full_v[:, :16*channels], full_h[:16*channels]
    db, snr, order = rank_lines(v, h, hz)
    candidates = v, h, db, snr, order
    j, energy, observation = carrier
    direct = direct_carrier(observation, h[j], energy)
    if direct is not None and db[j] > 12:
        y, sigma, noise = direct
        harmonic = int(h[j])
        n = len(y)//10
        y = y[:n*10]
        obs = observation[:n*10, None]
        aux = confirmation(y, obs, np.array([harmonic]))
        coherent = float((1-aux[-1][0]/aux[-2][0]).clip(0, 1))
        info = dict(method='Continuous carrier phase', harmonic=harmonic,
                    line_hz=int(harmonic*hz), db=rounded(db[j]), channels=channels,
                    harmonics=[harmonic], coherence=rounded(coherent, 4),
                    line_fraction=rounded(energy, 4), phase_noise=rounded(noise, 4))
        if coherent > .8:
            return Trace('audio', y, info, np.full(n, coherent), .25 if y.std()<.55 else 1.,
                         sigma=sigma, phasors=aux if n <= 240 else None,
                         rapid=fast_carrier(obs[:,0],harmonic,noise) if hz==50 else None)
    top = order[:4]
    idx = top[(db[top] > max(2, db[top[0]]-16)) | (top == top[0])]
    h, v, snr, db = h[idx], v[:, idx], snr[idx], db[idx]
    if np.max(np.abs(v)) < 1.e-6:
        raise WeakSignal('No power-line harmonics found in the audio.')
    seed = track(v, h, snr)
    y, residual, weights = refine(v, h, snr, seed)
    strength, profile = evidence(v, residual)
    n = len(y)//10
    per_sec = profile[:n*10].reshape(n, 10).mean(1)
    if select:
        a, b = useful_span(per_sec)
        if a or b < n:
            best = measure_hum(audio[a*FS:b*FS], hz, False)
            best.start = a
            best.notes.append(f'Used {a}–{b} s, where the hum was most continuous.')
            return best
    line = float(db.max())
    coherent = float(np.median(strength))
    quality = np.clip((line-1)/11, 0, 1)**.7 * .58 + min(1., np.sqrt(coherent)*2.4)*.42
    if y.std() < .55:
        quality *= .25
    info = dict(method='Joint harmonic phase', harmonic=int(h[0]),
                line_hz=int(h[0]*hz), db=rounded(line), channels=channels,
                harmonics=[int(a) for a in np.unique(h)], coherence=rounded(coherent, 4),
                weight=rounded(np.median(weights), 7))
    notes = []
    if line < 4 or coherent < .022:
        notes.append('The electrical hum is faint or intermittent.')
    if y.std() < .55:
        notes.append('A nearly fixed tone carries little timing information.')
    sigma = 1.6
    if line >= 15 and coherent > .78:
        extra = detail(y, residual, h)
        if extra is not None:
            y, sigma, noise = extra
            info.update(method='Fine harmonic phase', phase_noise=rounded(noise, 4))
    spectrum = None
    if sigma >= 1 and n <= 240 and quality >= .18:
        broad = line >= 4 and coherent > .035 and channels <= 4
        locked = None
        if broad:
            full_v, full_h = follow_harmonics(audio, hz, y)
            locked = lock_overtones(y, full_v, full_h, idx)
            # A broad search tests dozens of weak lines. Only keep that
            # solution when it found usable energy beyond the lower band.
            if locked is None or locked[2].max() <= 22:
                broad = False
        if not broad:
            low, orders = phasors(audio, hz, 22)
            locked = lock_overtones(y, low, orders, idx, False)
        if locked is not None:
            y, v, h, weight = locked
            if broad:
                spectrum = confirmation(y[:n*10], full_v[:n*10], full_h)
                info['checked_harmonics'] = int(full_h[-1])
            info.update(method='Coherent overtone tracking',
                        harmonics=np.unique(h).astype(int).tolist(),
                        weight=rounded(weight, 7))
        # A constant transfer function is less plausible over long scenes.
        # Keep the longer-window path restricted to measured hum.
        if (hz == 50 and 28 <= n <= 180 and channels <= 4 and quality >= .28
                and (n <= 100 or (line >= 4 and coherent >= .10))):
            tracked = noise_tracking(audio, hz, y[:n*10], np.unique(h))
            if tracked is not None:
                y, full, orders, idx = tracked
                v, h = full[:,idx], orders[idx]
                spectrum = confirmation(y, full, orders)
                info.update(method='Noise-weighted overtone tracking',
                            harmonics=np.unique(h).astype(int).tolist(),
                            checked_harmonics=int(orders[-1]))
    aux = confirmation(y[:n*10], v[:n*10], h) if n <= 240 else None
    if sigma>=1 and aux is not None:
        info['supported_harmonics'] = distinct_lines(spectrum if spectrum is not None else aux)
    if (hz == 50 and sigma >= 1 and 28 <= n <= 180 and channels <= 4
            and (n <= 100 or (line >= 4 and coherent >= .10))
            and quality >= .28 and acoustic.MODEL.is_file()):
        # Refine only the trajectory used to generate proposals. Leave the
        # direct observations and their phase origin unchanged. A candidate
        # must still agree with the physical carriers after retrieval.
        original = y[:n*10]
        result = acoustic.denoise(*follow_harmonics(audio, hz, original, True), original)
        if result is not None:
            y, correction = result
            info.update(acoustic_correction_mhz=rounded(correction, 4))
    result = Trace('audio', y[:n*10], info, per_sec, quality, sigma=sigma, notes=notes,
                   phasors=aux, spectrum=spectrum)
    if hz==50 and 28<=n<=120 and channels<=4 and sigma>=1 and quality>=.18:
        other = reacquire(audio,result,*candidates)
        if other is not None:
            return other
    return result


def confirmation(frequency, v, harmonic):
    """Retain a compact, temporary phase observation for each second.

    Only narrow-band phasors are necessary. Discard these after scoring.
    """
    n = len(frequency)//10
    k = harmonic*2*np.pi/1000
    phase = (np.cumsum(frequency)-frequency/2)/10
    z = v*np.exp(-1j*phase[:, None]*k)
    power = np.mean(np.abs(v)**2, axis=0)
    return (phase.reshape(n, 10).mean(1), z.reshape(n, 10, len(k)).mean(1),
            k, power, (power-abs(z.mean(0))**2).clip(0))


def cross_observation(x, hz, y):
    """Measure overtones relative to the moving optical carrier.

    The acoustic transfer function of each line is unknown. Only phase
    consistency across the duration matters, never absolute phase.
    """
    v, h = follow_harmonics(x, hz, y)
    use = h <= 20
    phase, z, _, power, _ = confirmation(y, v[:, use], h[use])
    noise = np.maximum(.065*power, (abs(z)**2).mean(0)).clip(.003)
    return phase, z, noise, h[use]


def cross_support(observed, trajectories):
    """Score shared-phase evidence in short high-rate reference excerpts.

    Marginalize whether each harmonic is present. A rising prior penalty
    on weak lines limits the effect of unrelated narrowband sounds.
    """
    phase, z, noise, h = observed
    n = len(phase)
    channels = len(h)//int(h[-1])
    step = np.exp((1j*2*np.pi/1000)*(phase-trajectories))
    rotation = np.ones_like(step)
    energy = np.empty((len(step), len(h)))
    for j in range(0, len(h), channels):
        rotation *= step
        energy[:, j:j+channels] = abs(rotation@z[:, j:j+channels]/n)**2
    ll = -n*np.log1p(-np.clip(energy/noise, 0, .987))
    penalty = np.where(h <= 4, 2., np.where(h % 2 == 0, 4., 6.))
    return np.logaddexp(0., .88*ll-penalty).sum(1)/channels


def phase_support(observed, references):
    """Compare electrical phase trajectories, allowing for clock drift.

    Each harmonic has unknown complex amplitude. A time-linear phase residual
    is shared across harmonics with a weak prior on recorder clock error.
    Returned values are relative scores only, never probabilities.
    """
    phase, z, k, power, var = observed
    n = len(phase)
    ref = ndi.gaussian_filter1d(references.astype(float), .60, axis=1)
    t = np.arange(n)-(n-1)/2
    reg = 1/(var+.01)
    total = np.empty((len(ref), 3))
    # A shift below the one-second retrieval interval may be material at
    # higher harmonics. Use the best of three sub-second alignments.
    for i, shift in enumerate((-.8, 0., .8)):
        p = np.cumsum(ref, axis=1)-ref*(.5-shift)
        diff = phase-p
        diff -= diff.mean(1, keepdims=True)
        bias = (diff @ t)/(t @ t)
        diff -= bias[:, None]*t
        gradient, curvature = np.zeros(len(ref)), np.zeros(len(ref))
        for j in range(len(k)):
            stim = np.exp(1j*k[j]*diff)
            mean = (stim @ z[:, j])/n
            gradient += np.imag((stim @ (t*z[:, j]))*np.conj(mean))*k[j]*reg[j]
            curvature += np.abs(mean)**2 * k[j]**2 * reg[j]
        slope = (gradient / (curvature*(t @ t)+1.e-7)).clip(-2, 2)
        diff -= slope[:, None]*t
        strength = np.zeros(len(ref))
        for j in range(len(k)):
            mean = (np.exp(1j*k[j]*diff) @ z[:, j])/n
            fraction = np.square(np.abs(mean))/(power[j]+.01)
            strength -= np.log1p(-np.clip(fraction, 0, .99999))
        total[:, i] = 10*n*strength-.03*(bias+slope)**2
    return total.max(axis=1)


def phase_fit(observed, references):
    """Fit the measured carriers to each proposed grid interval.

    Optimize a common time displacement and a constant relative clock
    error. For each harmonic, profile out its unknown complex amplitude.
    The offset prior has 4 mHz scale. In the timing update we orthogonalize
    the two regressors to stay well-conditioned on slowly varying intervals.

    Return relative fit scores and diagnostics. Samples across harmonics are
    dependent, so neither the scores nor their gaps are probabilities.
    """
    phase, z, k, power, variance = observed
    n = len(phase)
    r = ndi.gaussian_filter1d(references.astype(float), .48, axis=1)
    t = np.arange(n)-(n-1)/2
    tt = t @ t
    diff = phase-(np.cumsum(r, axis=1)-.5*r)
    diff -= diff.mean(1, keepdims=True)
    trend = (r @ t)/tt
    speed = r-r.mean(1, keepdims=True)-trend[:, None]*t
    ss = (speed*speed).sum(1)
    bias = (diff @ t)/tt
    shift = np.clip((diff*speed).sum(1)/(ss+1.e-6), -1.6, 1.6)
    cap = power+.01
    self_fit = 10*n*np.sum(-np.log1p(-(power-variance)/cap))
    for step in range(4):
        offset = diff-bias[:, None]*t-shift[:, None]*speed
        gradient, curvature = np.zeros_like(diff), np.zeros(len(bias))
        ll = np.zeros(len(bias))
        for j in range(len(k)):
            stim = np.exp(1j*k[j]*offset)
            mean = (stim @ z[:, j])/n
            strength = abs(mean)**2
            ll -= np.log1p(-(strength/cap[j]).clip(0, .9999999))
            if step < 3:
                weight = 1/np.maximum(.001, cap[j]-strength)
                gradient += (stim*(k[j]*z[:, j])*np.conj(mean[:, None])).imag*weight[:, None]
                curvature += strength*k[j]**2*weight
        if step < 3:
            delta = ((gradient @ t)-.05*(bias-shift*trend)/16)/(curvature*tt+.05/16)
            move = (gradient*speed).sum(1)/(curvature*ss+1.e-4)
            bias += delta.clip(-2.5, 2.5)
            shift = (shift+move.clip(-.75, .75)).clip(-1.6, 1.6)
    drift = bias-shift*trend
    support = 10*n*ll-.5*(drift/4)**2
    # Regularize phase losses in proportion to duration. Self-fit estimates
    # the coherent power available from the clip without an archive.
    ceiling = max(self_fit, support.max())
    losses = ceiling-support+max(.75, n*.06)
    confidence = .67*np.clip((self_fit/n)**.4, .25, 1.)
    return -np.log(losses), confidence, drift, shift, support, self_fit


def broad_fit(observed, references, drift, shift, deficit):
    """Check all measured lines, including weak ones outside the seed.

    Hold the clock and alignment fixed at the narrow-band fit. Each
    candidate predicts a phase evolution. Rotate away that phase, measure
    the energy that remains coherent and compare with local noise. A soft
    threshold discounts numerous chance contributions from quiet bins.
    The result is a relative score. Adjacent bands need not be independent.
    """
    phase, z, k, power, _ = observed
    n = len(phase)
    r = ndi.gaussian_filter1d(references.astype(float), .48, axis=1)
    t = np.arange(n)-(n-1)/2
    diff = phase-np.cumsum(r, axis=1)+.5*r
    diff -= diff.mean(1, keepdims=True)
    diff -= drift[:, None]*t + shift[:, None]*(r-r.mean(1, keepdims=True))
    step = np.exp(1j*2*np.pi/1000*diff)
    rotation = np.ones_like(step)
    channels = int((k == k[0]).sum())
    strength = np.empty((len(diff), len(k)))
    # Harmonics are ordered consecutively, starting at one. Use the same
    # angle across channels, with independent complex amplitudes.
    for j in range(0, len(k), channels):
        rotation *= step
        strength[:, j:j+channels] = abs(rotation @ z[:, j:j+channels]/n)**2
    local = np.maximum((abs(z)**2).mean(0).clip(.003), .035*power)
    noise = (local-abs(z.mean(0))**2).clip(.002)
    panel = np.logaddexp(0., .935*n*strength/noise-3.5).sum(1)-.5*(drift/4)**2
    floor = max(.75, .06*n)+.9*max(0., deficit)
    return -np.log(panel.max()-panel+floor), panel
