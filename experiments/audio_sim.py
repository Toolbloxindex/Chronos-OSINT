"""Signal-only simulation for learning acoustic phase residuals.

The generator synthesizes complex tones, their background bands and a set
of noisy initializations. No files, timestamps or recordings are inputs.
All deviations are in mHz. The hidden path includes a constant clock term.
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.linalg import solveh_banded
from scipy import signal


def simulate_grid(rng,n):
    # A range of spectral slopes, inter-area oscillations and load ramps.
    uniform = rng.uniform
    t = np.arange(n)*.1
    m = 2*n+600
    f = np.fft.rfftfreq(m,.1)
    p = uniform(1.65,2.55)
    corner = np.exp(uniform(np.log(.12),np.log(.52)))
    white = uniform(.05,.4)
    power = np.exp(uniform(.12,1.66))/(corner**p+(10*f)**p)
    power += white/(1+f/.8)
    for _ in range(rng.integers(1,5)):
        peak = np.exp(uniform(-3.3,-.25))
        width = np.exp(uniform(-5.,-2.4))
        power += uniform(.2,.8)/peak**.65*np.exp(-.5*((f-peak)/width)**2)
    y = np.fft.irfft(np.fft.rfft(rng.normal(size=m))*power)[:n]*np.sqrt(10)
    y -= y.mean()
    if rng.random()<.78:
        y += uniform(1.,16.)*np.sin(2*np.pi*t*uniform(.0045,.020)+uniform(0.,2*np.pi))
    if rng.random()<.30:
        y += rng.normal()*uniform(1.,9.)*np.tanh((t-uniform(0,t[-1]))/uniform(.45,4.))
    if rng.random()<.24:
        y += rng.normal()*uniform(1.,6.)*(t-t.mean())/(n*.05)
    y *= min(1.,32./(y.std()+1.e-6))
    return y+rng.normal()*uniform(6.,36.)


def synthesize(rng,n,num=74):
    # One row every 100 ms. Treat the observed bins as complex baseband.
    y = simulate_grid(rng,n)
    t = np.arange(n)*.1
    h = np.arange(1,num+1)
    u = rng.uniform
    def normal(*shape):
        return rng.standard_normal(shape)
    def slow(k,m=1):
        steps = int(n/k)+2
        knots = normal(steps,m)
        j = np.arange(n)/k
        k0 = np.floor(j).astype(int)
        return knots[k0]+(j-k0)[:,None]*(knots[k0+1]-knots[k0])
    def complex_noise():
        return (normal(n,num)+1j*normal(n,num))*.7071
    # Sparse overtones. The fundamental need not dominate a recording.
    first = rng.choice([1,2,4,6,8,10,12,16],p=[.082,.55,.18,.07,.045,.025,.024,.024])
    strength = np.exp(u(-1.25,1.24))
    open_lines = u(.19,.91)
    active = rng.random(num)<np.where(h%2==0,open_lines,open_lines*u(.03,.4))
    amp = (active+.009)*np.exp(normal(num)*.93)
    amp *= np.minimum(1.,(5./h)**u(.78,1.75))*u(.23,.9)
    amp[1:12:2] += np.exp(normal(6)*.65)*u(.08,.38)
    amp *= np.where(h%2==0,1.,.53)
    if rng.random()<.4:
        amp *= 1.+u(1.,8.)*np.exp(-.5*((h-u(13.,58.))/u(1.,7.))**2)
    amp *= u(.25,.62)/max(.01,amp.max())
    amp[first-1] = 1.
    amp *= strength
    # Hold a mixture of phase-stable and sporadically disturbed lines.
    slow_level=slow(u(16.,110.))*u(.01,.29)
    individual=slow(u(15.,130.),num)*u(.03,.28)
    delta=slow(u(24.,150.),num)*u(.01,.21)
    if rng.random()<.29:
        jump=(t>u(t[-1]*.08,t[-1]*.92))[:,None]
        delta += jump*normal(1,num)*u(.06,1.2)
        individual += jump*normal(1,num)*u(.04,.44)
    angle = u(-np.pi,np.pi,num)
    phase = (np.cumsum(y)-.5*y)*.1
    a = amp*np.exp(slow_level+individual+1j*(angle+delta+phase[:,None]*(2*np.pi/1000*h)))
    # Noise floor with correlated bursts and pink room noise.
    speech = u(.16,2.65)
    room = np.exp(slow(u(8.,75.))*u(.04,.28))
    env = slow(u(2.,10.))
    band = slow(u(3.,16.),6)
    b = band[:,np.minimum((h-1)//12,5)]
    contrast = np.maximum(0.,.75*env+.43*b-.42)
    color = np.minimum(14.,np.exp(contrast*speech*.77))
    noise_scale = room*np.sqrt((1.+color**2)/2)
    noise = complex_noise()
    rho = u(.05,.35)
    noise[1:] += rho*noise[:-1]
    obs = a+noise*noise_scale
    # Occasional unrelated tones, including stationary device clocks.
    for j in range(rng.poisson(1.7)):
        k = rng.integers(num)
        fr = rng.choice([0.,u(-4.,4.)])
        wd = normal()*u(.001,.12)
        obs[:,k] += np.exp(u(-1.7,.35))*np.exp(2j*np.pi*(fr*t+wd*t*t/2))
    side = noise_scale**2*rng.gamma(u(2.1,3.7),1./2.62,(n,num))
    side *= np.exp(normal(1,num)*.21)
    # A noisy estimated carrier before reweighting, with smooth trend errors.
    # This initialization is used only to rotate the synthesized observations.
    # The model receives the estimate fitted to the noisy observations below.
    init = ndi.gaussian_filter1d(y,u(8.,28.))
    scale = u(.6,2.4)/np.sqrt(.20+strength)
    init += (slow(u(25.,70.))[:,0]*scale+normal()*scale*.53)
    return y, obs, side, h, init


def solve_phase(z,weights,lam):
    n=len(z)
    d=np.zeros((3,n))
    d[0]=weights
    d[0,:-2]+=lam
    d[0,1:-1]+=4*lam
    d[0,2:]+=lam
    d[1,:-2]-=2*lam
    d[1,1:-1]-=2*lam
    d[2,:-2]+=lam
    return solveh_banded(d,z*weights,lower=True,check_finite=False)


def fit_path(raw,side,h,initial):
    # Reproduce the local noise-weighted phase fit. The simulator works in
    # complex baseband, after the equivalent moving Fourier demodulation.
    k=h*2*np.pi/1000
    phase=(np.cumsum(initial)-.5*initial)/10
    a0=np.median(abs(raw),axis=0).clip(1.e-8)
    a=raw/a0
    b=side/(a0*a0)
    local=ndi.uniform_filter1d(np.minimum(b,100.),6,axis=0)
    background=np.quantile(b,.45,axis=0).clip(.05,4.)
    local=np.maximum(local,b*.25)
    for step in range(7):
        z=a*np.exp(-1j*phase[:,None]*k)
        if not step:
            amplitude=np.mean(z/np.maximum(np.abs(z),1.2),axis=0)
        residual=abs(z-amplitude)**2
        floor=.5*(np.median(residual,axis=0).clip(.05,4.)+background)
        w=1/(floor[None,:]+.25*local+.5*residual)
        total=w.sum(0)
        amplitude=(w*z).sum(0)/total
        power=abs(amplitude)**2
        sigma=(w*w*residual).sum(0)/total
        strength=power*total/sigma.clip(.2,2.)
        trust=np.clip((strength-12.)/15.,0.,1.)
        trust*=np.minimum(1.,np.exp((27+15*step-h)/5.))
        trust[np.argmax(strength*(h<=12))]=1.
        precision=w*trust
        weights=(precision @ (power*k*k)).clip(1.e-10)
        gradient=(precision*z) @ (-1j*k*amplitude.conj())
        adjusted=phase+np.clip(gradient.real/weights,-90.,90.)
        phase=solve_phase(adjusted,weights,250.)
    return np.gradient(phase)*10
