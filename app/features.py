"""Signal estimates in Hz relative to nominal frequency.
All traces start three seconds into the selected clip. Never read creation dates.
"""
from pathlib import Path
from fractions import Fraction
import json
import subprocess

import numpy as np
from scipy import ndimage as ndi

FS = 2400
TRIM = 3


def probe(path):
    path = Path(path).resolve(strict=True)
    raw = subprocess.check_output([
        'ffprobe','-v','error','-protocol_whitelist','file',
        '-show_entries','stream=codec_type,width,height,avg_frame_rate,duration,channels,start_time:format=duration',
        '-of','json',str(path)], timeout=45)
    return json.loads(raw)


def camera_rate(path, nominal, offset, seconds):
    """Check typical frame cadence against a misleading container rate (notably 60 vs 30)."""
    out=subprocess.check_output(['ffprobe','-v','error','-protocol_whitelist','file',
        '-select_streams','v:0','-read_intervals',f'{offset}%+{seconds}',
        '-show_entries','packet=pts_time','-of','csv=p=0',str(path)],timeout=60)
    t=[]
    for row in out.splitlines():
        try:t.append(float(row.split(b',')[0]))
        except ValueError:pass
    if len(t)<50:return nominal,False
    delta=np.diff(np.sort(t))
    median=float(np.median(delta))
    if median<=0:return nominal,False
    rate=min((15,23.976,24,25,29.97,30,50,59.94,60,90,120),key=lambda v:abs(v-1/median))
    irregular=float((np.abs(delta-1/nominal)>.003).mean())>.005
    if irregular and abs(1/median-nominal)>nominal*.12:
        rate=round(rate) if abs(rate-round(rate))<.08 else rate
        return float(rate),True
    return nominal,irregular


def decode(path, kind, offset=0, seconds=120):
    """Use the first stream of each type. Video is sampled in camera orientation."""
    path = Path(path).resolve(strict=True)
    streams = probe(path)['streams']
    info = next((s for s in streams if s['codec_type']==kind), None)
    if not info:
        return None, None
    if not 0 <= offset < 86400 or not 15 <= seconds <= 900:
        raise ValueError('Provide a 15 to 900 second window and a valid offset')
    args = ['ffmpeg','-nostdin','-v','error','-protocol_whitelist','file','-threads','3','-filter_threads','2',
            '-noautorotate','-i',str(path),'-sn','-dn']
    if kind=='audio':
        ch = int(info['channels'])
        if not 1<=ch<=8:
            raise ValueError('Unsupported channel count')
        buf = subprocess.check_output(args+['-ss',str(offset),'-t',str(seconds),'-vn',
            '-map','0:a:0','-ar',str(FS),'-f','f32le','-'],timeout=300)
        return np.frombuffer(buf,dtype='<f4').reshape(-1,ch),FS
    fps = float(Fraction(info['avg_frame_rate']))
    fps,resample=camera_rate(path,fps,offset,seconds)
    h = int(info['height'])
    if not (10<=fps<=120 and 120<=h<=4320 and 120<=int(info['width'])<=7680):
        raise ValueError('Unsupported camera dimensions or frame rate')
    first = int(offset*fps)
    stop = int((offset+seconds)*fps)
    # Stream row means, keeping only the small matrix instead of decoded frames.
    if (stop-first)*h > 45_000_000:
        raise ValueError('Use a shorter segment for this recording size')
    filt=f'trim=start={offset}:duration={seconds},fps={fps},' if resample else f'trim=start_frame={first}:end_frame={stop},'
    cmd = args+['-an','-map','0:v:0','-vf',
        filt+'extractplanes=y,scale=32:ih:flags=area,format=gray,settb=AVTB,setpts=N/FRAME_RATE/TB',
        '-fps_mode','passthrough','-pix_fmt','gray','-f','rawvideo','-']
    parts=[]
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as proc:
        while True:
            buf = proc.stdout.read(128*h*32)
            if not buf:
                break
            parts.append(np.frombuffer(buf,dtype='u1').reshape(-1,h,32).mean(axis=2))
        if proc.wait() or not parts:
            raise ValueError('Video decode failed or empty excerpt')
    return np.concatenate(parts),fps


def standard(x):
    y = np.asarray(x, dtype=float)
    if not np.all(np.isfinite(y)) or y.std() < 1e-10:
        raise ValueError('Insufficient signal variation')
    return (y-y.mean())/y.std()


def mic(x, hz, harmonic=2):
    block = FS//10
    v = x[:len(x)//block*block].reshape(-1, block, x.shape[1])
    p = np.fft.rfft(v, axis=1)[:,round(hz*harmonic/10),:]
    f = np.abs(np.fft.fftfreq(len(p), .1))
    ps = np.abs(np.fft.fft(p,axis=0))**2
    ratio = ps[f<=.125].mean(0)/(ps[(f>=.45)&(f<=1.5)].mean(0)+1e-20)
    ch = int(ratio.argmax())
    z = ndi.gaussian_filter1d(p[:,ch],4)
    phase = np.unwrap(np.angle(z))/(harmonic*2*np.pi)
    y = ndi.gaussian_filter1d(phase,9,order=1)*10
    return y[30:-30:10],float(10*np.log10(max(ratio[ch],1e-12))),ch


def optical(m, fps, hz):
    # The strongest low spatial-frequency component picks out horizontal bands.
    m = np.asarray(m, dtype=float)
    m = m-m.mean(0)
    m -= m.mean(1)[:,None]
    bins = np.fft.rfft(m,axis=1)[:,1:6]
    k = 1+np.argmax(np.std(bins,axis=0))
    z = bins[:,k-1]
    strength = float(np.std(z))
    if strength < 1e-8:
        raise ValueError('No measurable row variation')
    # When the expected lamp frequency aliases away from DC, demodulate
    # at that carrier first to reject low-frequency scene movement.
    alias = 2*hz - round(2*hz/fps)*fps
    t = np.arange(len(m))/fps
    if abs(alias)>1:
        z = z*np.exp(-2j*np.pi*alias*t)
        z = ndi.gaussian_filter1d(z,.12*fps)
    else:
        xy = np.c_[z.real,z.imag]/strength
        x,y = xy.T
        a,b,c,d,e = np.linalg.lstsq(np.c_[x*x,x*y,y*y,x,y],np.ones(len(x)),rcond=None)[0]
        A = np.array([[a,b/2],[b/2,c]])
        if np.linalg.eigvalsh(A)[0]>0:
            xy = (xy+np.linalg.solve(A,[d,e])/2) @ np.linalg.cholesky(A)
            z = xy[:,0] + 1j*xy[:,1]
    phase = np.unwrap(np.angle(z))/(4*np.pi)
    q = ndi.gaussian_filter1d(phase,fps,order=1,mode='nearest')*fps
    return np.interp(np.arange(TRIM,round(len(m)/fps)-TRIM),t,q)


def estimates(x, m, fps, hz):
    # Keep both the fixed and quality-selected audio estimators for comparison.
    signals, diagnostics = {}, {}
    if x is not None and len(x)>=15*FS:
        candidates = []
        for h in (1,2,3,4,6,8):
            a,power,ch = mic(x,hz,h)
            if np.isfinite(a).all() and np.std(a)>1e-8:
                candidates.append((power,h,ch,a))
                if h==2:
                    signals['double'] = a
        if candidates:
            power,h,ch,a = max(candidates,key=lambda row:row[0])
            signals['audio'] = a
            diagnostics.update(harmonic=h,channel=ch+1,tone_contrast_db=round(power,2))
    if m is not None and len(m)>=14.95*fps:
        try:
            q = optical(m,fps,hz)
            if np.isfinite(q).all() and q.std()>1e-8:
                signals['video'] = q
        except (ValueError,np.linalg.LinAlgError):
            pass
    if signals:
        n = min(map(len,signals.values()))
        signals = {k:v[:n] for k,v in signals.items()}
    if 'audio' in signals and 'video' in signals:
        a,v = signals['audio'],signals['video']
        corr = float(np.corrcoef(a,v)[0,1])
        diagnostics['av_agreement'] = round(corr,4)
        if 'double' in signals:
            signals['equal'] = (standard(v)+standard(signals['double']))/2
        if diagnostics['tone_contrast_db']>=10 and corr>=.55:
            signals['auto'] = .75*standard(v)+.25*standard(a)
            diagnostics['used'] = 'both'
        else:
            signals['auto'] = v
            diagnostics['used'] = 'video'
    elif signals:
        mode = 'video' if 'video' in signals else 'audio'
        signals['auto'] = signals[mode]
        diagnostics['used'] = mode
    return signals, diagnostics
