"""Alternative simulated moving-light training regime.

A mix of fixtures on three AC phases can change its apparent optical
phase by a third of a cycle as a camera moves, even with no change in grid
frequency. The third circular moment is invariant to that idealized jump.
Its usefulness depends on exposure, noise and the fixture electronics, so
also retain the original rotations. All observations here are simulated.
"""
import math
import torch
import torch.nn.functional as F

PHASE_LAGS = (1, 2, 3, 4, 5, 6, 8, 10, 13, 16, 20, 24)
PHASE_INPUTS = 12*len(PHASE_LAGS)+12


def moments(z):
    """Time-delay products invariant to the overall phase and gain."""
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
    # Cap outliers, then integrate in time before the nonlinear
    # transformation to avoid amplifying high-frequency image noise.
    pad = torch.cat((small[:,:,:1],small,small[:,:,-1:]),2)
    a = .24*pad[:,:,:-2]+.52*small+.24*pad[:,:,2:]
    a = a/(.16+a.abs())
    two = a*a
    three = two*a
    x2 = two.mean(1)
    x3 = three.mean(1)
    p2 = x2 / (.22+x2.abs())
    p3 = x3 / (.19+x3.abs())
    cols = []
    for k in PHASE_LAGS:
        j = 2*k
        def product(v):
            return v[...,j:]*v[...,:-j].conj()
        for v in (product(w).mean(1), product(ph), product(robust),
                  product(p2), product(p3), product(three).mean(1)):
            cols.extend((F.pad(v.real,(k,k)),F.pad(v.imag,(k,k))))
    x = norm[:,0].log()
    moment = small.abs().mean(1)
    together = mean*trimmed.conj()
    # Real rotational invariants are even under conjugation.
    cols.extend((mean.abs(),trimmed.abs(),moment,level.mean(1)/norm[:,0],
                 (x-x.mean(1,keepdim=True)).clamp(-4.,4.)*.5,together.real,
                 x2.abs(),x3.abs(),(ph*ph*p2.conj()).real,
                 (robust*robust*robust*p3.conj()).real,
                 a.abs().mean(1),w.abs().amax(1)*.25))
    return torch.stack(cols,1)


def fixtures(legacy,target,theta,hz,time,row,col,band,val,logscale,normal,choose,phasor):
    """Synthesize moving patches illuminated by multiple banks of lights.

    Each circuit has a different spatial gain, mounting location and phase.
    Include both discrete switches and continuously changing mixtures,
    camera timing error, anti-flicker exposure, and scene contamination.
    """
    pi = math.pi
    b,cells,t = legacy.shape
    # Slow camera clock errors and auto exposure. A jump of a third
    # of a cycle should be separable from a sustained frequency shift.
    binphase = (time*logscale(.015,1.3)+val()+.04*band(22)).remainder(1.)-.5
    clock = logscale(.01,.44)*(binphase+band(15)*.29+band(1)*.16)
    clock = clock+choose(.16)*band(68)*val(.02,.84)
    duration = (.07+.68*val()+logscale(.02,.73)*(.6*band(44)+.12*band(6)+.25*band(11)))
    duration = (duration+choose(.32)*.32).clamp(.015,1.68)
    gain = torch.sinc(duration)
    angle = theta+clock+pi*duration
    # Residual spatial slope after correcting an imperfect pitch estimate.
    pitch = val(-.24,.24)+choose(.22)*val(-.52,.52)
    screen = 2*pi*(pitch*row+val(-.06,.06)*col)
    center = val(-pi,pi)
    sharpness = val(1.6,15.)
    shades = logscale(.15,2.1)
    traverse = logscale(1.,6.)
    signs = val(-1.,1.)
    phase_spread = logscale(.025,.75)
    def circuit(j):
        sign = val(-1.,1.)
        orientation = (sign*col+signs*row)*val(1.,5.)
        # Lighting changes along the route, including abrupt transitions.
        area = (band(28)+.46*band(7)+.22*band(3)+orientation+val(-.6,.6)
                +.41*torch.sin(2*pi*time*traverse*.04+val(-pi,pi)))
        visible = sharpness*area
        phase = center+2*pi*j/3+phase_spread*(normal(1,1)+.3*band(38))
        radiance = (.35*band(16,cells)+.22*band(4,cells)+.16*normal(cells,1))
        var = phase_spread*(.21*band(17,cells)+.06*normal(cells,1))
        return visible,phasor(phase+var)*torch.exp((shades*radiance).clamp(-2.2,2.2))
    pairs = [circuit(j) for j in range(3)]
    weights = torch.stack([p[0] for p in pairs],1)
    parts = torch.stack([p[1] for p in pairs],1)
    field = (weights.softmax(1)*parts).sum(1)
    ux = val(.005,.15)
    global_lamp = phasor(center+ux*band(10))
    field = (field+logscale(.005,.6)*global_lamp)
    contamination = (logscale(.02,1.4)*(.5*band(29)+.26*band(6)+.10*band(2)))
    envelope = (contamination+.18*band(16,cells)).clamp(-2.8,2.8).exp()
    primary = field*phasor(angle+screen)
    # A higher optical harmonic can alias onto the conjugate sideband.
    other = choose(.68)*logscale(.008,.58)*field.conj().square()
    other = other*phasor(-2*angle+val(-pi,pi)+row*val(-22.,22.))
    signal = (primary*gain+other*torch.sinc(2*duration))*envelope
    # Independent lamp electronics and image motion.
    drift = val(-1.,1.)*logscale(.035,1.9)
    pwm = choose(.17)*logscale(.015,.64)*phasor(
        time*(2*pi*drift)+row*val(-8.,8.)+col*val(-3.,3.)+val(-pi,pi)+.08*band(35))
    pwm = pwm*torch.sigmoid(5.*band(47))
    def complex_noise(n=1,d=1):
        return torch.complex(band(d,n),band(d,n))*.7071
    # Include global exposure artifacts and independently moving edges.
    spread = logscale(.02,.75)
    edge = complex_noise(cells)+spread*complex_noise(cells,2)
    edge = edge*(.7*band(4,cells)+.4*band(18,cells)).clamp(-2.4,2.1).exp()
    edge += logscale(.02,.36)*complex_noise()*phasor(val(-12.,12.)*row)
    edge += logscale(.005,.17)*complex_noise(1,3)
    level = logscale(.01,1.65)
    bursts = (.31*band(3)+.51*band(23)+.4*band(55))*val(.3,1.6)
    noisy = signal+pwm+level*edge*bursts.clamp(-2.8,2.8).exp()
    observation = torch.where(choose(.58).bool(),noisy,legacy)
    return moments(observation),target,observation
