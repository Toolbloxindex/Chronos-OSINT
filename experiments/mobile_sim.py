"""Random rolling-shutter phasors for the moving-camera experiment.

All examples are mathematical simulations. No images, sensor identifiers,
calendar readings or reference waveforms enter this generator. The power
bands are smooth approximations to spectrum statistics, in millihertz per
octave. The lamps, exposure, movement, timing and noise are randomized.
"""
import math
import torch
import torch.nn.functional as F

# 4 Hz analytic observations. Each lag below is a half-window in ticks.
MOBILE_LAGS = (1, 2, 3, 4, 5, 6, 8, 10, 13, 16, 20)
MOBILE_INPUTS = 6*len(MOBILE_LAGS)+6


def mobile_features(z):
    """Lag products between the same cells and two coherent components."""
    eps = 1.e-6
    level = z.abs()
    norm = level.square().mean(1,keepdim=True).sqrt().clamp_min(eps)
    w = z / norm
    small = w / (.24+w.abs())
    small = small / small.abs().square().mean(1,keepdim=True).sqrt().clamp_min(eps)
    mean = w.mean(1)
    trimmed = small.mean(1)
    ph = mean / (.12+mean.abs())
    robust = trimmed / (.08+trimmed.abs())
    cols = []
    for k in MOBILE_LAGS:
        prod = (w[:,:,2*k:]*w[:,:,:-2*k].conj()).mean(1)
        direct = ph[:,2*k:]*ph[:,:-2*k].conj()
        other = robust[:,2*k:]*robust[:,:-2*k].conj()
        for v in (prod, direct, other):
            cols.extend((F.pad(v.real,(k,k)),F.pad(v.imag,(k,k))))
    x = norm[:,0].log()
    moment = small.abs().mean(1)
    together = mean*trimmed.conj()
    cols.extend((mean.abs(),trimmed.abs(),moment,level.mean(1)/norm[:,0],
                 (x-x.mean(1,keepdim=True)).clamp(-4.,4.)*.5,together.real))
    return torch.stack(cols,1)


def simulate_mobile(batch, ticks, device, alternate=None):
    pi = math.pi
    b,t = batch,ticks
    cells = 32
    def rand(*shape):
        return torch.rand(b,*shape,device=device)
    def normal(*shape):
        return torch.randn(b,*shape,device=device)
    def val(lo=0.,hi=1.):
        return lo+(hi-lo)*rand(1,1)
    def logscale(lo,hi):
        return val(math.log(lo),math.log(hi)).exp()
    def choose(p):
        return (rand(1,1)<p).float()
    def band(samples,channels=1):
        a = normal(channels, max(3,int(t/samples)+1))
        if samples <= 1:
            return a[:,:,:t]
        return F.interpolate(a,size=t,mode='linear',align_corners=True)*1.21
    def phasor(a):
        return torch.complex(a.cos(), a.sin())

    # Draw independent histories from a mixture of spectra. Randomize
    # scale, peak width, mean frequency and occasional larger excursions.
    n=2*t
    levels = torch.tensor([[5.4,4.8,3.5,1.6,.8,.5,.3,.16,.08,.04],
                           [12.7,9.5,6.3,3.7,1.3,.55,.42,.18,.1,.05],
                           [10.3,15.,9.6,2.8,1.,.6,.74,.3,.15,.06],
                           [4.5,3.5,4.6,3.6,1.4,.4,.2,.08,.04,.03]],
                          device=device)
    kind = torch.randint(0,4,(b,),device=device)
    amp = levels[kind]*torch.exp(.24*normal(10))
    f = torch.arange(n//2+1,device=device).float()*4/n
    where = (f[None,:].clamp_min(1/500)*192*logscale(.85,1.25)[:,0]).log2().clamp(0,9)
    index = where.floor().long().clamp(0,8)
    width = (2**index)*(n/768.)
    bins = torch.lerp(amp.gather(1,index),amp.gather(1,index+1),where-index)/width.sqrt()
    bins[:,0]=0
    z = torch.complex(normal(n//2+1),normal(n//2+1))
    spec = n*.5*z*bins*logscale(.62,1.65)[:,0]
    sig = torch.tensor([18.,52.,39.,36.],device=device)
    base = normal(1)*sig[kind,None]
    def path(sd):
        spec_s = spec*torch.exp(-.5*(2*pi*f*sd).square())
        y = torch.fft.irfft(spec_s,n=n)[:,t//2:t//2+t] + base
        return y.clamp(-194.,194.)
    truth = path(.04)
    target = torch.stack([path(1.6),path(.90)],1)

    shift = normal(1,1)*logscale(.6,6.)
    # Integrated cycles observed at the frame clock.
    hz = truth[:,None]+shift
    theta = ((hz.cumsum(2)-.5*hz)*(.001*pi)) + val(-pi,pi)
    eta = logscale(.012,1.7)
    exposure = eta*(.10*band(1)+.23*band(4)+.44*band(17)+.47*band(41))
    # Coarsely quantized presentation clocks and variable exposure.
    time = torch.arange(t,device=device).float()[None,None,:]/4
    quant = torch.frac(10.+time*logscale(.018,1.2)+val())
    exposure = exposure+choose(.54)*logscale(.03,.92)*(quant-.5)
    exposure += choose(.26)*val(-2.2,2.2)*torch.tanh(band(58)*3.)
    angle = theta+exposure
    light = phasor(angle)

    # In a cell, several light sources can have different amplitudes,
    # wiring phases, positions and abrupt changes of visibility.
    row = ((torch.arange(cells,device=device)//4+.5)/8-.5)[None,:,None]
    col = ((torch.arange(cells,device=device)%4+.5)/4-.5)[None,:,None]
    readout = val(-.60,.60)+choose(.11)*val(-1.25,1.25)
    wave = phasor(2*pi*(readout*row+val(-.2,.2)*col))
    shape = 1.+.5*normal(cells,1)
    strength = logscale(.03,1.4)
    shade = (strength*(.5*band(28,cells)+.42*band(7,cells)+.2*band(2,cells)))
    scene = ((shape + shade).abs()+.08)
    lamp = phasor(strength*.20*band(15,cells)+.38*normal(cells,1))
    lamp = lamp*torch.exp((strength*.46*band(45)).clamp(-2.,2.))
    for j in (1,2):
        rot = 2*pi*j/3+val(-.9,.9)
        appear = torch.sigmoid(val(1.,8.)*(band(34)+.5*band(7)+
                                row*val(-4.,4.)+col*val(-3.,3.)+val(-1.,1.)))
        lamp = lamp+choose(.68)*logscale(.24,2.8)*appear*phasor(rot)
    gain = (logscale(.1,1.6)*(.58*band(36)+.18*band(6))).clamp(-2.4,2.4).exp()
    # Long exposures close to an exact number of lighting cycles can
    # attenuate the signal or change its sign.
    sign = (band(28)+.2*band(4)+.4+val(-.01,.01)*hz).tanh()
    gain = gain*torch.where(choose(.22).bool(),sign,1.)
    fade = torch.sigmoid(5.*(band(50)-.2))
    gain = gain*(1.-choose(.35)*fade)
    primary = wave*light*lamp
    # At common video rates the fourth harmonic can fold onto the
    # conjugate of the second harmonic. It is the same lamp.
    conjugate = choose(.53)*logscale(.015,1.05)*phasor(val(-pi,pi)-2*angle-2*pi*row*val(.5,4.5))
    actual = (primary+conjugate)*gain*scene

    # Static PWM and unrelated lighting. High-contrast moving edges add
    # both localized and spatially correlated contamination.
    drift = val(-1.4,1.4)*logscale(.01,1.)
    clock = time*2*pi*drift+val(-pi,pi)+.08*band(30)
    pwm = choose(.24)*logscale(.02,1.5)*phasor(clock+val(-9.,9.)*row+
             val(-4.,4.)*col)*torch.sigmoid(4*band(65))
    small = torch.complex(normal(cells,t),normal(cells,t))*.71
    blur = torch.complex(band(2,cells),band(2,cells))*.71
    mix = val(.01,.8)
    motion = (1.-mix)*small+mix*blur
    motion *= (.56*band(8,cells)+.28*band(2,cells)).clamp(-2.4,2.1).exp()
    global_motion = torch.complex(normal(1,t),normal(1,t))*.71
    shape = phasor(2*pi*row*val(-2.8,2.8)+2*pi*col*val(-1.8,1.8))
    motion += logscale(.04,.62)*global_motion*shape
    motion += choose(.4)*logscale(.05,.7)*torch.complex(band(3),band(3))
    bursts = (.33*band(3)+.51*band(16)+.37*band(45))*val(.3,1.8)
    std = logscale(.07,6.2)
    noise = motion*std*bursts.clamp(-2.8,2.8).exp()
    observation = actual+noise+pwm
    if alternate is not None:
        return alternate(observation,target,theta,hz,time,row,col,band,val,logscale,
                         normal,choose,phasor)
    return mobile_features(observation),target,observation
