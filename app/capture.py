"""Private, bounded decoding. The matcher never sees metadata, names or dates.

We use the presentation time of each decoded frame, in seconds since the cut.
This is camera cadence information, not a calendar timestamp.
"""
from pathlib import Path
from functools import lru_cache
import json
import re
import subprocess
from time import monotonic

import numpy as np

import apple

FS = 8000
ROWS, COLS = 64, 32
FORMATS = ('mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,ogg,wav,flac,mp3,aac,'
           'aiff,asf,avi,amr,ape,caf,mpeg,mpegts,mpegvideo,ac3,wv,opus,flv,'
           'h264,hevc,m4v,mxf,ac4,alac,au,w64')
LIMITS = ['-format_whitelist', FORMATS, '-max_alloc', '268435456']

class Cancelled(Exception):
    """The local operator stopped the current read or search."""

@lru_cache(maxsize=1)
def supports_fd():
    """Prefer a seekable anonymous input for uploads on POSIX hosts."""
    for binary in ('ffprobe', 'ffmpeg'):
        probe = subprocess.run([binary, '-v', 'error', '-protocols'], timeout=10,
                               capture_output=True, stdin=subprocess.DEVNULL)
        if b'fd' not in probe.stdout.split(b'Output:')[0].split():
            return False
    return True


def source(path):
    if not hasattr(path, 'fileno'):
        return ['-protocol_whitelist', 'file'], str(Path(path).resolve(strict=True)), ()
    path.seek(0)
    fd = path.fileno()
    if supports_fd():
        return ['-protocol_whitelist', 'fd', '-fd', str(fd)], 'fd:', (fd,)
    return ['-protocol_whitelist', 'file'], f'/dev/fd/{fd}', (fd,)


def execute(cmd, timeout, cancel=None, progress=None, fds=()):
    if cancel is not None and cancel.is_set():
        raise Cancelled()
    start = monotonic()
    with subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, pass_fds=fds) as proc:
        try:
            while True:
                try:
                    data, detail = proc.communicate(timeout=.5)
                    break
                except subprocess.TimeoutExpired as pending:
                    if cancel is not None and cancel.is_set():
                        raise Cancelled()
                    if monotonic()-start > timeout:
                        raise ValueError('Decoding timed out. Try a shorter excerpt.')
                    if progress and pending.stderr:
                        tt = re.findall(rb'\bpts_time:([\d.]+)', pending.stderr[-4096:])
                        if tt:
                            progress(float(tt[-1]))
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.communicate()
    if proc.returncode:
        raise ValueError('Cannot decode that file. Try a local MP4, MOV, WebM, WAV, FLAC or MP3.')
    return data, detail

def describe(path, cancel=None):
    options, uri, fds = source(path)
    cmd = ['ffprobe', '-v', 'error', *options, *LIMITS, '-show_entries',
           'stream=index,codec_type,codec_name,width,height,pix_fmt,channels,duration,start_time:'
           'stream_disposition=attached_pic:format=duration,format_name,start_time', '-of', 'json',
           uri]
    data, _ = execute(cmd, 35, cancel, fds=fds)
    result = json.loads(data)
    streams = {}
    for st in result.get('streams', []):
        kind = st.get('codec_type')
        if kind in ('video','audio') and not st.get('disposition',{}).get('attached_pic'):
            streams.setdefault(kind, st)
    if not streams:
        raise ValueError('No audio or video stream was found.')
    container = result.get('format', {})
    if ('video' in streams and 'mov' in container.get('format_name', '').split(',')
            and container.get('start_time') in ('0.000000', '0')):
        streams['video']['movie'] = True
    duration = float(result.get('format',{}).get('duration',0) or 0)
    return streams, duration if np.isfinite(duration) and duration > 0 else 0

def decode(path, stream, offset, seconds, cancel=None, progress=None):
    if not (0 <= offset < 86400 and 1 <= seconds <= 900):
        raise ValueError('Invalid excerpt. Choose a start within a day and up to 900 seconds.')
    video = stream['codec_type']=='video'
    if video:
        w, h = int(stream['width']), int(stream['height'])
        if min(w,h)<48 or max(w,h)>8192 or w*h>34_000_000:
            raise ValueError('Unsupported frame dimensions.')
        fast = apple.frames(path, stream, offset, seconds, execute, cancel, progress)
        if fast is not None:
            return fast
    options, uri, fds = source(path)
    pixels = int(stream.get('width', 0))*int(stream.get('height', 0))
    threads = '8' if video and pixels <= 2_500_000 else '4' if video else '2'
    args = ['ffmpeg', '-nostdin', '-nostats', '-hide_banner', '-v',
            'info' if video else 'error', *options, *LIMITS, '-threads', threads, '-filter_threads', '2',
            '-noautorotate']
    if offset:
        args += ['-ss',str(offset)]
    args += ['-i', uri, '-sn', '-dn',
             '-map', '0:'+str(int(stream['index'])), '-map_metadata', '-1']
    if not video:
        ch = int(stream.get('channels',0))
        if not 1 <= ch <= 8:
            raise ValueError('Unsupported number of audio channels.')
        # Anchor gaps to the media clock. Do not remove silent intervals.
        args += ['-t',str(seconds),'-vn','-af',f'aresample={FS}:async=1:first_pts=0',
                 '-ar',str(FS),'-f','f32le','-']
        buf,_ = execute(args, 180, cancel, fds=fds)
        a = np.frombuffer(buf,dtype='<f4').reshape(-1,ch)
        if not np.all(np.isfinite(a)):
            raise ValueError('Invalid audio samples.')
        return a
    # Area averages at 16 bits preserve small changes in dim lights. Keep a
    # grid, not a single frame average, so moving objects can be downweighted.
    gray = 'extractplanes=y,' if stream.get('pix_fmt','').startswith(('yuv','yuva','nv','p01')) else ''
    filters = (f'trim=duration={seconds},' + gray +
               f'scale={COLS}:{ROWS}:flags=area,format=gray16le,showinfo=checksum=0')
    args += ['-an','-vf',filters,'-fps_mode','passthrough',
             '-frames:v','54000','-pix_fmt','gray16le','-f','rawvideo','-']
    buf, detail = execute(args, 600, cancel, progress, fds)
    a = np.frombuffer(buf,dtype='<u2').reshape(-1,ROWS,COLS)
    stamps = re.findall(rb'\[Parsed_showinfo_[^]]+\]\s+n:\s*\d+\s+pts:\s*(-?\d+)\s+pts_time:',detail)
    clock = re.search(rb'\[Parsed_showinfo_[^]]+\]\s+config in time_base:\s*(\d+)/(\d+)',detail)
    if not clock or not len(a) or len(stamps)<len(a):
        raise ValueError('Could not read the camera clock. Try audio only.')
    t = np.asarray(stamps[:len(a)],dtype=np.float64) * int(clock[1]) / int(clock[2])
    if not np.all(np.isfinite(t)) or t[-1]-t[0] <= 0 or np.any(np.diff(t)<0):
        raise ValueError('Invalid camera timestamps. Try a continuous excerpt.')
    keep = np.r_[True, np.diff(t)>0] & (t < seconds) & (t >= -0.001)
    if not keep.all():
        t, a = t[keep], a[keep]
    if len(t)<2:
        raise ValueError("No complete frames in that excerpt.")
    return a,t
