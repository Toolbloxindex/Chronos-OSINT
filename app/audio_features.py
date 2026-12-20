"""Frequency and phase features for an acoustic residual estimator.

Each short-time line is expressed relative to its observed complex amplitude.
Only nuisance-normalized motion reaches the model. The representation contains
no reference data, calendar information or absolute signal phase.
"""
import numpy as np
from scipy import ndimage as ndi

N_LINES = 12
GROUP = 5


def calibration(z, local):
    background = np.quantile(local,.45,axis=0).clip(.05,4.)
    energy = ndi.uniform_filter1d(np.minimum(local,100.),6,axis=0)
    energy = np.maximum(energy,.25*local)
    amp = np.mean(z/np.maximum(np.abs(z),1.2),axis=0)
    for _ in range(3):
        err = abs(z-amp)**2
        floor = .5*(np.median(err,axis=0).clip(.05,4.)+background)
        w = 1/(floor[None,:]+.25*energy+.5*err)
        total = w.sum(0)
        amp = (w*z).sum(0)/total
    var = np.maximum((w*abs(z-amp)**2).sum(0)/total,1.e-6)
    snr = abs(amp)**2*total**2/((w*w*abs(z-amp)**2).sum(0).clip(1.e-5))
    return amp, var, w, snr


def acoustic_features(raw, side, orders, reference):
    """Output at 2 Hz. All input series refer to 0.1 second bin centers."""
    width = GROUP
    n = len(reference)//width
    m = n*width
    q = np.asarray(reference[:m],dtype='d')
    h = np.asarray(orders,dtype='d')
    tau = (np.cumsum(q)-q*.5)*.1
    norm = np.median(abs(raw[:m]),axis=0).clip(1.e-9)
    z = (raw[:m]/norm)*np.exp(-2j*np.pi/1000*tau[:,None]*h)
    side = side[:m]/(norm**2)
    amp, var, w, snr = calibration(z,side)
    importance = snr * (1.+np.minimum(h,45.)/12)**.65
    importance *= np.where(h%2==0,1.35,1.)
    keep = np.argsort(-importance)[:N_LINES]
    h, gain, power = h[keep], np.abs(amp[keep]), snr[keep]
    unit = np.maximum(np.sqrt(var[keep]),.035)
    phasor = np.exp(-1j*np.angle(amp[keep]))
    a = z[:,keep]*phasor
    b = w[:,keep]
    def group(x):
        return x.reshape(n,width,-1).mean(1)
    def fixed(x):
        return np.broadcast_to(x,(n,len(h)))
    v = group(a*b)/np.maximum(group(b),1.e-8)
    clean = v-gain
    residual = group(abs(a-v.repeat(width,axis=0))**2)
    precision = np.maximum(group(b),1.e-7)
    noise = group(side[:,keep])
    rel = v*gain/(gain**2+unit**2/width)
    angle = np.angle(v)
    # Share a temporal model across harmonics with different sensitivity.
    lines = np.stack([
        clean.real/unit, clean.imag/unit, rel.real, rel.imag, angle*.5,
        np.log(np.maximum(residual/unit**2,1.e-5))*.5,
        np.log(precision*unit**2+1.e-6)*.5,
        np.log(np.maximum(noise,1.e-6))*.5,
        fixed(np.log1p(power)*.5-1.6),
        fixed(np.log1p((gain/unit)**2)*.5),
        fixed(np.log(h*.125)), fixed(h/30.), fixed((h%2)*2.-1.),
        fixed(np.log(np.maximum(unit,.04))),
    ],axis=2)
    a = group(q)[:,0]
    slope = np.gradient(a)*2
    acc = np.gradient(slope)*2
    spread = ndi.gaussian_filter1d(a,4.,mode='nearest')
    slower = ndi.gaussian_filter1d(a,11.,mode='nearest')
    z0 = np.zeros_like(a)
    aux = np.stack([(a-a.mean())/10., a-spread, (a-slower)/2., slope, acc,
                    z0+np.log(.02+np.std(a)/6.), z0+np.log(.02+np.std(slope)),
                    z0+np.log(.02+np.std(acc)),
                    (np.arange(n)<3)*1.,(np.arange(n)>=n-3)*1.],axis=1)
    return (np.clip(lines,-5,5).astype('f'),np.clip(aux,-5,5).astype('f'),a)
