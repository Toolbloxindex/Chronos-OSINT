"""Cross-check a difficult moving-camera search with measured light phases.

A walk between lamps can move the apparent phase abruptly. A second search
emphasizes changes of frequency. It has exactly the same reference samples
and valid starts as the original position search. Score the union, with no
extra credit for the same start appearing twice. The second test uses three
frequency estimates and phase differences measured in the original cells.
They all see the same pixels. The scores are not probabilities.
"""
import numpy as np
from scipy import ndimage as ndi

import isolate
import motion
from traces import corr

LAGS = (1, 2, 3, 4, 6, 9, 12)


def directions(z):
    """Unit phase differences and relative strengths, at 1 Hz.

    Pair each small area with itself and also compare the frame-wide
    projection. The scale of a bright tile cannot dominate the former.
    """
    k = motion.pitch(z)
    a = z * motion.rotation(16,k)[None,:,None]
    u = ndi.gaussian_filter1d(a,2.,axis=0)[5::10]
    u /= np.maximum(np.sqrt(np.mean(abs(u)**2,axis=(1,2),keepdims=True)),1.e-5)
    result = []
    for v in (u.reshape(len(u),-1), u.mean((1,2))[:,None]):
        for d in LAGS:
            product = v[d:]*v[:-d].conj()
            value = (product/(.15+abs(product))).mean(1)
            amplitude = abs(value)
            phase = value/np.maximum(amplitude,1.e-9)
            # Favor nearby pairs. Long lags may straddle a lighting change.
            factor = 1./4 if d<=4 else (.3 if v.shape[1]>1 else .35)/3
            factor *= .75 if v.shape[1]>1 else .25
            result.append((d,phase,amplitude*factor/max(amplitude.sum(),1.e-6)))
    return result


def observe(m, timing, z, info):
    """Measure illumination before and after rejecting local motion.

    The normalized measurement applies the high-pass before spatial
    pooling, so a moving bright object has less influence on small tiles.
    Discard the tiles as soon as the phase differences have been measured.
    """
    n = len(z)//10
    if (not 90<=n<=200 or info['phase_lock'] < .20 or info['coherence'] < .30
            or info['scan_support'] <= .55 or abs(info['spatial_bin']) < .125
            or info['db'] < 10 or info['uncertainty_mhz'] > 7.5):
        return None
    h = m if info['scan_axis']=='rows' else m.transpose(0,2,1)
    w = isolate.windows(timing,n)
    # Work in short slabs to bound memory, retaining the six neighboring
    # frames that the curvature and temporal normalization can reach.
    samples = np.empty((len(h),16,8),'f')
    for start in range(0,len(h),384):
        end = min(start+384,len(h))
        a,b = max(start-6,0),min(end+6,len(h))
        x = np.log(np.clip(h[a:b].astype('f')/256,10.,245.))
        x = np.pad(x,((1,1),(0,0),(0,0)),mode='reflect')
        d = x[1:-1]-.5*(x[2:]+x[:-2])
        scale = np.sqrt(ndi.uniform_filter1d(d*d,11,axis=0).clip(0)+1.e-8)
        v = (d/scale)[start-a:end-a]
        samples[start:end] = v.reshape(len(v),16,h.shape[1]//16,8,h.shape[2]//8).mean((2,4))
    other = (w@samples.reshape(len(h),-1)).reshape(n*10,16,8)
    if motion.pitch(other)*np.sign(info['spatial_bin']) < .10:
        return None
    path = motion.phase_path(other)[0]
    if not np.all(np.isfinite(path)):
        return None
    return path, directions(z)+directions(other)


def proposal(trace):
    """Estimate a slope-sensitive trajectory without consulting a grid."""
    mix = .45*trace.y+.30*trace.phase_path[0]+.25*trace.rotations[0]
    y = mix[35:-30:10]
    return np.ascontiguousarray(y+.5*(y-ndi.gaussian_filter1d(y,4.)),dtype=float)


def similarity(a,b):
    v = b-b.mean(1,keepdims=True)
    u = a-a.mean()
    c = (v@u)/np.sqrt(np.maximum((v*v).sum(1)*(u@u),.0001))
    return c, -np.log(1.-c.clip(0.,.9995)**2)


def losses(a,b,scale):
    return np.log(.03+1./(1.+((a-b)/scale)**2)).mean(1)


def velocity(y, refs):
    """Compare local changes, wider changes and absolute motion."""
    s,t = np.diff(y), np.diff(refs,axis=1)
    v,w = y-ndi.gaussian_filter1d(y,5.), refs-ndi.gaussian_filter1d(refs,5.,axis=1)
    x,z = y-ndi.gaussian_filter1d(y,2.5), refs-ndi.gaussian_filter1d(refs,2.5,axis=1)
    level,l = similarity(y,refs)
    slope,r = similarity(s,t)
    wide = similarity(y[3:]-y[:-3],refs[:,3:]-refs[:,:-3])[1]
    change = similarity(v,w)[1]
    curvature = similarity(np.diff(s),np.diff(t,axis=1))[1]
    strength = .35*r+.20*wide+.20*change+.10*l+.15*curvature
    robust = (losses(s,t,1.)+losses(x,z,2.)+losses(v,w,2.)+losses(y,refs,2.))*.25
    return strength, robust, level, slope


def angular(phase, observations):
    """Heavy-tailed penalty for phase errors, allowing lighting changes."""
    out = np.zeros(len(phase))
    # Integrate in double precision first. The resulting unit vectors
    # have a bounded range, so the distance calculation can use float32.
    p = phase.astype('F')
    for d in LAGS:
        turn = p[:,d:]*p[:,:-d].conj()
        for lag, value, weight in observations:
            if lag != d:
                continue
            e = value.astype('F')
            d2 = (2.-2.*(turn.real*e.real-turn.imag*e.imag)).clip(0.,4.)
            loss = 0.
            for scale in (.15,.38):
                loss += np.log(.02+1./np.square(1.+d2/(scale*scale)))
            # Two encodings and two bandwidths, averaged together.
            out += .25*np.einsum('ij,j->i',loss,weight.astype('f'))
    return out


def evaluate(trace, raw):
    y = ndi.gaussian_filter1d(raw.astype(float),1.6,axis=1,mode='nearest')[:,3:-3]
    tracks = (trace.y,trace.phase_path[0],trace.rotations[0])
    estimates = [x[35:-30:10] for x in tracks]
    measures = [velocity(x,y) for x in estimates]
    strength = sum(w*v[0] for w,v in zip((.45,.40,.15),measures))
    cost = sum(w*v[1] for w,v in zip((.50,.35,.15),measures))
    phase = np.exp(-4j*np.pi*.001*(np.cumsum(raw,axis=1,dtype=float)-.5*raw))
    angle = angular(phase,trace.rotations[1])
    path = strength+.6*cost
    score = path+1.6*angle
    return score, path, cost, angle, measures, estimates, y


def compare(tables):
    """Rank the union of two shortlists. Never join two electrical grids."""
    valid = [(g,t) for g,t in tables.items() if len(t.scores)]
    if not valid or any(t.extra is None or t.raw is None or t.extra.raw is None for _,t in valid):
        return None
    p = valid[0][1].plan
    trace = p.trace
    if p.rate != 1 or trace.rotations is None:
        return None
    cols = []
    for g,t in valid:
        if t.count != t.extra.count:
            return None
        x = np.r_[t.starts,t.extra.starts]
        times,ix = np.unique(x,return_index=True)
        raw = np.concatenate((t.raw,t.extra.raw))[ix]
        cols.append((np.full(len(ix),g),times,raw))
    grids,times,raw = (np.concatenate(col) for col in zip(*cols))
    count = sum(t.count for _,t in valid)
    if len(raw)<40:
        return None
    score,path,cost,angle,measures,x,refs = evaluate(trace,raw)
    if not np.isfinite(score).all():
        return None
    j = int(score.argmax())
    near = (grids==grids[j]) & (abs(times-times[j])<=2.)
    far = (grids!=grids[j]) | (abs(times-times[j])>10.)
    if far.sum()<20:
        return None
    def gap(v):
        return float(v[near].max()-v[far].max())
    rivals = []
    for k in np.argsort(-score):
        if far[k] and all(grids[a]!=grids[k] or abs(times[a]-times[k])>10. for a in rivals):
            rivals.append(k)
            if len(rivals)>=39:
                break
    if len(rivals)<19:
        return None
    y = refs[j]
    q = x[0]
    u,v = q-q.mean(), y-y.mean()
    halves = np.array_split(np.arange(len(y)),2)
    stats = dict(correlation=corr(q,y),changes=corr(np.diff(q),np.diff(y)),
                 halves=[corr(q[h],y[h]) for h in halves],
                 bias=float((q-y).mean()), fit=float((q-y).std()),
                 variation=float(np.std(q)), ref_variation=float(np.std(y)),
                 gain=float((u@v)/max(u@u,1.e-10)), separation=gap(score),
                 top=float(score[j]), log_score=float(score[j]),
                 runner=float(score[rivals[0]]), tail_gap=float(score[j]-score[rivals[18]]),
                 distinct=len(rivals)+1,
                 alignment_spread=float(max(1.,abs(times[near & (score>=score[j]-.04)]-times[j]).max())),
                 rotation_gap=gap(angle), velocity_gap=gap(path), robust_gap=gap(cost),
                 lowest_correlation=float(min(m[2][j] for m in measures)),
                 lowest_changes=float(min(m[3][j] for m in measures)),
                 max_bias=float(max(abs((a-y).mean()) for a in x)),
                 slope_halves=[corr(np.diff(q[h]),np.diff(y[h])) for h in halves])
    return dict(start=float(times[j]),grid=str(grids[j]),count=count,stats=stats,
                query=q, reference=y, plan=p,
                alternatives=[(str(grids[k]),float(times[k]),float(score[j]-score[k]))
                              for k in rivals[:3]])
