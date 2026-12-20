"""Independent scene simulator for moving-camera controls.

Build the observations on the actual 64 × 32 measurement grid, never on a
frequency or feature array. Inputs are one-second measured mains readings.
The simulated camera walks past lamps with different phases, sees uneven
surfaces and integrates over a changing shutter exposure. This is a stress
test for specific artifacts. It does not validate any camera model.
"""
import numpy as np
from scipy import ndimage as ndi

PROFILES = ('walk', 'mixed', 'dark', 'pwm')


def render(y, rng, fps, profile='walk', portrait=False):
    if profile not in PROFILES:
        raise ValueError('Unknown scene')
    seconds = len(y)
    h,w = (32,64) if portrait else (64,32)
    swapped = int(rng.integers(2))
    direction = np.array([1,-1])[swapped]
    t = np.arange(round(seconds*fps))/fps
    keep = rng.random(len(t))>.003
    keep[[0,-1]]=True
    t = t[keep]
    def drift(width):
        interval=max(1.,fps*width)
        grid=np.arange(-interval,len(t)+2*interval,interval)
        return np.interp(np.arange(len(t)),grid,rng.normal(size=len(grid)))
    ppm = rng.normal(0.,35.)
    rate = (1.+ppm*1.e-6)
    jitter = 1.e-5*rng.standard_normal(len(t))
    # A small change in frame duration can produce several timestamp
    # rounding boundaries in a row. The sensor has its own drift.
    t += .002*drift(9.)
    t -= t[0]
    pts = np.round(t*600)/600
    sensor = rate*t+jitter
    readout = rng.uniform(.26,.86)/fps
    readout = min(.0175, readout)
    offset = rng.uniform(-.45,.45)
    u = np.arange(-100,100*seconds+101)*.01
    f = np.interp(u+offset,np.arange(seconds)+.5,y)
    if profile=='pwm':
        # The same apparent carrier, driven by an unrelated oscillator.
        f = np.full_like(f,rng.uniform(-50.,50.))
        f += rng.normal(0.,1.5)*np.sin(.6*u)
    phase = np.interp(sensor,u,(np.cumsum(f)-.5*f)*1.e-5)
    lamp = np.exp(2j*np.pi*(100.*sensor+2.*phase))
    gait = 2*np.pi*(rng.uniform(1.35,2.1)*t+.06*drift(1.8))
    # Continuous camera movement through a textured field in world coordinates.
    pan = t*rng.uniform(1.6,4.7)+1.9*drift(2.)+.5*np.cos(gait*.5)
    pan -= pan.min()
    vertical = 1.8*drift(1.)+.91*np.sin(gait)
    roll = .015*np.sin(gait*.5)+.035*drift(1.1)
    wall = (h+56,w+64+int(np.ptp(pan)))
    def panel(scale):
        a = ndi.gaussian_filter(rng.normal(size=wall),scale)
        return (a/a.std()).astype('f')
    tex = 115+26*panel(6.)+19*panel(1.8)+6*panel(.54)
    a = rng.uniform(0.,2*np.pi)
    b = a + (rng.uniform(.12,.75) if profile=='walk' else rng.choice([1,-1])*2*np.pi/3)
    mix = np.clip(.52+.3*panel(16.),0.,1.)
    mod = mix*np.exp(1j*a)+(1.-mix)*np.exp(1j*b)
    k = rng.uniform(.043,.13) if profile=='walk' else rng.uniform(.012,.065)
    if profile=='dark':
        k=0.
    # Integrate sinusoidal brightness over the exposure interval.
    if profile=='walk':
        exposure = np.clip(rng.uniform(.003,.007)+.00065*drift(4.),.002,.009)
    else:
        exposure = np.clip(.008+.0024*drift(3.)+.0006*drift(.32),.002,.015)
    gain = np.clip(1.+.06*drift(4.),.78,1.22)
    lamp *= np.sinc(100.*exposure)*np.exp(1j*np.pi*100.*exposure)
    lamp *= k
    rr = (np.arange(h)+.5)/h
    rows = np.exp(2j*np.pi*100*readout*direction*rr)
    i,j = np.indices((h,w))
    frames = np.empty((len(t),h,w),np.uint16)
    for start in range(0,len(t),96):
        s = slice(start,start+96)
        angle = roll[s,None,None]
        c = np.array([i+28+vertical[s,None,None]-(j-w*.5)*angle,
                      j+24+pan[s,None,None]+(i-h*.5)*angle],dtype='f')
        def view(field):
            return ndi.map_coordinates(field,c,order=1,mode='nearest',prefilter=False)
        bg = view(tex)*gain[s,None,None]
        signal = (view(mod)*lamp[s,None,None]*rows[None,:,None]).real
        image = bg*(1.+signal)+rng.normal(0,.35,bg.shape)
        frames[s] = np.rint(256*image).clip(0,65535)
    if portrait:
        frames = frames.transpose(0,2,1).copy()
    meta = dict(profile=profile, fps=float(fps), portrait=bool(portrait), scan_direction=int(direction),
                readout_s=readout, sensor_ppm=ppm, time_offset_s=offset, modulation=k)
    return frames,pts,meta
