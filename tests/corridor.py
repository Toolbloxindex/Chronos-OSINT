"""Independent stress test for a camera walking beneath several fixtures.

The physical scene is generated at pixel level from a longitudinal
coordinate and orientation. Separate circuits can change the apparent
phase abruptly. A different light source supplies the unrelated PWM
condition. Frames use a quantized presentation clock.
"""
import numpy as np
from scipy import ndimage as ndi

PROFILES=('hall','offices','lift','screen')


def render(y,rng,fps=60.,profile='hall',portrait=False):
    if profile not in PROFILES:
        raise ValueError('Unknown corridor scene.')
    n=len(y)
    h,w=(32,64) if portrait else (64,32)
    sign=(-1)**int(rng.integers(2))
    t=np.arange(round(n*fps))/fps
    keep=rng.random(len(t))>.004
    keep[0]=keep[-1]=True
    t=t[keep]
    def drift(width):
        period=max(1.,fps*width)
        grid=np.arange(-period,len(t)+2*period,period)
        return np.interp(np.arange(len(t)),grid,rng.normal(size=len(grid)))
    ppm=rng.normal(0.,30.)
    sensor_rate=1.+ppm*1.e-6
    t+=.0016*drift(9.)
    t-=t[0]
    pts=np.round(t*600)/600 if rng.random()<.78 else np.round(t*60000)/60000
    actual=sensor_rate*t+rng.normal(0.,.000022,len(t))
    # Readout, camera orientation, lamp phase and location are independent.
    readout=rng.uniform(.24,.80)/fps
    readout=min(.0158,readout)
    offset=rng.uniform(-.45,.45)
    step=np.arange(-200,n*200+201)/200
    f=np.interp(step+offset,np.arange(n)+.5,y)
    if profile=='screen':
        # The independent oscillator can be close to the target grid.
        x0=rng.uniform(-48.,48.)
        f=x0+rng.uniform(.8,17.)*np.sin(rng.uniform(.07,.45)*step)
        f+=np.interp(step,t,drift(5.))*rng.uniform(.24,2.1)
    theta=np.interp(actual,step,(np.cumsum(f)-.5*f)*1.e-5*np.pi*2)
    gait=2*np.pi*(t*rng.uniform(1.33,2.18)+.08*drift(2.))
    depth=1.4*drift(4.)+t*rng.uniform(1.1,2.6)
    u=3.*depth+1.6*drift(1.4)+np.cos(gait*.5)*.8
    u-=u.min()
    vertical=2.2*drift(1.2)+1.2*np.sin(gait)
    roll=.018*np.sin(gait)+.024*drift(1.1)
    extent=(h+50,w+50+int(np.ptp(u)))
    def panel(scale):
        a=ndi.gaussian_filter(rng.normal(size=extent),scale)
        return (a/a.std()).astype('f')
    tex=(116.+32.*panel(5.5)+22.*panel(1.8)+7.*panel(.52)).clip(12,242)
    # Illumination pools come from the physical distances to the two
    # nearest fixtures, with a much weaker ambient component.
    yy,xx=np.indices(extent)
    spacing=rng.uniform(28.,78.)
    xx=xx+panel(18.)*3.+yy*rng.uniform(-.25,.25)
    r=xx/spacing+2
    ij=np.floor(r).astype(int);mix=r-ij
    count=ij.max()+3
    angles=2*np.pi*rng.integers(0,3,size=count)/3 + rng.uniform(-np.pi,np.pi)
    spread=.08 if profile in ('hall','screen') else .32
    angles+=rng.normal(0,spread,len(angles))
    sources=np.exp(1j*angles)*rng.uniform(.50,1.30,size=count)
    level=8. if profile in ('hall','screen') else 4.
    left=1/(1.+np.exp(level*(mix-.5)))
    spatial=(left*sources[ij]+(1-left)*sources[ij+1])
    spatial*=np.exp(1j*.06*panel(11.))*np.exp(.17*panel(15.))
    spatial=spatial.astype('F')
    if profile in ('hall','screen'):
        duration=np.clip(rng.uniform(.003,.0075)+.00031*drift(5.)+.00008*drift(.4),.001,.009)
        k=rng.uniform(.037,.129)
    elif profile=='offices':
        duration=np.clip(.007+.00135*drift(4.)+.00031*drift(.4),.002,.013)
        k=rng.uniform(.029,.095)
    else:
        duration=np.clip(.0091+.0021*drift(6.)+.00050*drift(.5),.004,.016)
        k=rng.uniform(.023,.11)
    gain=np.clip(1.+.04*drift(4.),.88,1.16)
    angle=200*np.pi*actual+theta+100*np.pi*duration
    # The second optical harmonic folds near the first at common frame rates.
    amp=rng.uniform(.03,.41)
    lamp1=k*np.sinc(100*duration)*np.exp(1j*angle)
    lamp2=k*amp*np.sinc(200*duration)*np.exp(2j*angle+1j*rng.uniform(-np.pi,np.pi))
    rows=np.exp(2j*np.pi*100.*readout*sign*(np.arange(h)+.5)/h)
    i,j=np.indices((h,w))
    frames=np.empty((len(t),h,w),np.uint16)
    for start in range(0,len(t),96):
        s=slice(start,start+96)
        z=roll[s,None,None]
        c=np.array([i+25+vertical[s,None,None]-(j-w*.5)*z,
                    j+21+u[s,None,None]+(i-h*.5)*z],dtype='f')
        def view(field):
            return ndi.map_coordinates(field,c,order=1,mode='nearest',prefilter=False)
        bg=view(tex)*gain[s,None,None]
        light=view(spatial)*rows[None,:,None]
        amount=(light*lamp1[s,None,None]+light**2*lamp2[s,None,None]).real
        image=bg*(1.+amount)+rng.normal(0,.40,bg.shape)
        frames[s]=np.rint(256*image).clip(0,65535)
    if portrait:
        frames=frames.transpose(0,2,1).copy()
    meta=dict(profile=profile,fps=float(fps),portrait=bool(portrait),scan_direction=sign,
              readout_s=readout,sensor_ppm=ppm,time_offset_s=offset,modulation=k,
              second_harmonic_ratio=amp)
    return frames,pts,meta
