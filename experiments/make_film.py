"""Synthetic audiovisual calibration recording. No ground truth in the MP4.

Render the 31 symmetric pendulum samples with pendulum.py first, then pass
the rendering folder and the desired MP4 path. The lamp, hum, room noise
and ticks are simulated. The measured UCD reference clock is UTC.
"""
from pathlib import Path
import argparse
import subprocess
import tempfile

import numpy as np
from scipy import signal
from scipy.io import wavfile

from bank import blocks, parse_day, utc
from archive import DEFAULT


def trajectory(root, seconds):
    start = parse_day('2015-07-14')+8*3600+42*60+17
    block = next(blocks('ie',root,begin=start,end=start+1))
    i = start-block.start
    knots = block.load()[i-2:i+seconds+3].astype(float)
    if len(knots)!=seconds+5 or abs(knots).max()>500:
        raise ValueError('The selected Irish reference interval is unavailable.')
    # Integrate the linear interpolation of measured one-second samples.
    prefix = np.r_[0,np.cumsum(.5*(knots[1:]+knots[:-1]))]
    def phase(t):
        j = (t+1.5).astype('i')
        a = (t+1.5)-j
        area = prefix[j]+a*(knots[j]+a*.5*(knots[j+1]-knots[j]))
        return 2*np.pi*(50*t+area/1000)
    return start, phase


def sound(path, phase, seconds):
    fs = 48000
    t = np.arange(fs*seconds)/fs
    rng = np.random.default_rng(41309)
    p = phase(t)
    # A quiet transformer, air noise and a clock escapement.
    x = .019*np.sin(4*p-.63)+.010*np.sin(2*p+.39)+.003*np.cos(8*p)
    x += signal.lfilter([.0012],[1,-.91],rng.normal(size=len(t)))
    for i in range(seconds):
        j = int(fs*(i+.50))
        u = t[:fs//4]
        strike = rng.normal(size=len(u))*np.exp(-u/.0045)
        for k,r in enumerate([946.,2141.,3527.,4039.]):
            strike += .58/(1+k*.1)*np.exp(-u/(.024-.004*k))*np.sin(2*np.pi*r*u*(1-.12*(i%2)))
        x[j:j+len(u)] += .034*strike
    gate = .5-.5*np.cos(np.minimum(1,np.minimum(t,seconds-t)/.03)*np.pi)
    wavfile.write(path,fs,np.rint(x.clip(-.9,.9)*gate*32767).astype('<i2'))


def frames(path, width, height):
    cmd=['ffmpeg','-nostdin','-v','error','-threads','2','-i',str(path/'p%02d.png'),
         '-threads','1','-frames:v','31','-pix_fmt','rgb24','-f','rawvideo','-']
    rgb = subprocess.check_output(cmd)
    if len(rgb)!=31*width*height*3:
        raise ValueError('Render 31 samples at a single size.')
    return np.frombuffer(rgb,dtype=np.uint8).reshape(31,height,width,3)


def render(folder, out, seconds=24, width=1280, root=DEFAULT):
    if out.exists():
        raise FileExistsError('Use a new MP4 filename.')
    start,phase = trajectory(root,seconds)
    print('Synthetic file start',utc(start).isoformat(),'· island of Ireland')
    fps = 30
    height = round(width*9/16)
    banks = frames(folder,width,height)
    t = np.arange(height,dtype='d')/height
    elapsed = (t-.5)*.017
    # Finite exposure integrates the 100 Hz modulation over a 5 ms shutter.
    # Limit the band contrast to a few percent of local intensity.
    depth = np.sinc(100*.005)*.090
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        soundfile = Path(temp)/'ticks.wav'
        sound(soundfile, phase, seconds)
        cmd = ['ffmpeg','-v','error','-n','-f','rawvideo','-s',f'{width}x{height}',
               '-pixel_format','rgb24','-framerate',str(fps),'-i','-','-i',str(soundfile),
               '-map_metadata','-1','-c:v','libx264','-preset','fast','-crf','16','-g','60',
               '-pix_fmt','yuv420p','-threads:v','3','-c:a','aac','-b:a','128k',
               '-movflags','+faststart',str(out)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
            for i in range(seconds*fps):
                # The full set of ray-traced poses repeats every 2 s.
                # Small roll-off of light is evaluated at every row time.
                pose=30-abs(i%60-30)
                wave = 1.+depth*np.cos(2*phase(i/fps+elapsed)+.68)
                gain = (wave**(1/2.2)).astype('f')
                value = banks[pose]*gain[:,None,None]
                pixels = np.clip(value+.5,0,255).astype('u1')
                encoder.stdin.write(pixels)
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError('Film encoding failed.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--seconds',type=int,default=24)
    p.add_argument('--width',type=int,default=1280)
    p.add_argument('--root',type=Path,default=DEFAULT)
    render(**vars(p.parse_args()))
