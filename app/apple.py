"""Optional macOS movie decode for the same luma plane and presentation clock.

The helper uses AVAssetReader with all external references forbidden. It
runs in a separate process with an inherited file descriptor and returns
the same spatial area averages as the main FFmpeg path. All other formats
and any unsupported track layout use the ordinary decoder.
"""
from functools import lru_cache
import os
from pathlib import Path
import platform
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile

import numpy as np

NATIVE = Path(__file__).resolve().parents[1]/'native'
BINARY = NATIVE / ('luma-' + platform.machine())
TILE = np.dtype([('seconds', '<f8'), ('luma', '<u2', (64, 32))])


def build():
    if sys.platform != 'darwin' or int(platform.mac_ver()[0].split('.')[0]) < 14:
        return
    if not shutil.which('clang++') or not shutil.which('pkg-config'):
        raise FileNotFoundError('Compile the optional movie decoder with clang++ and pkg-config.')
    flags = subprocess.check_output(['pkg-config', '--cflags', '--libs', 'libswscale', 'libavutil'],
                                    text=True, timeout=15)
    with tempfile.TemporaryDirectory(dir=NATIVE) as temp:
        target = Path(temp)/BINARY.name
        subprocess.run(['clang++', '-O3', '-std=c++17', '-fobjc-arc', '-Wno-deprecated-declarations',
                        '-framework', 'Foundation', '-framework', 'AVFoundation', '-framework',
                        'CoreVideo', '-framework', 'CoreMedia', str(NATIVE/'luma.mm'), '-o',
                        str(target), *shlex.split(flags)], check=True, timeout=90)
        target.replace(BINARY)
    available.cache_clear()


@lru_cache(maxsize=1)
def available():
    return (sys.platform == 'darwin' and BINARY.is_file() and os.access(BINARY, os.X_OK)
            and int(platform.mac_ver()[0].split('.')[0]) >= 14)


def eligible(stream):
    return (available() and not os.getenv('CHRONOS_SOFTWARE') and stream.get('movie')
            and stream.get('codec_name') in ('hevc', 'h264')
            and stream.get('pix_fmt') in ('yuv420p', 'yuvj420p', 'yuv420p10le'))


def frames(path, stream, offset, seconds, execute, cancel=None, progress=None):
    if not eligible(stream):
        return None
    opened = None
    try:
        # Keep paths and bytes out of process arguments. No image data is
        # retained by the server after the measurement is complete.
        start = float(stream['start_time'])
        duration = float(stream['duration'])
        if not (0 <= start <= .25 and 0 < duration and np.isfinite(duration)):
            return None
        if hasattr(path, 'fileno'):
            src = path
        else:
            src = opened = Path(path).open('rb')
        fd = src.fileno()
        if fd < 3 or not stat.S_ISREG(os.fstat(fd).st_mode):
            return None
        args = [str(BINARY), str(fd), str(offset), str(seconds), str(stream['width']),
                str(stream['height']), '10' if '10' in stream['pix_fmt'] else '8',
                '1' if stream['pix_fmt'].startswith('yuvj') else '0']
        buf, _ = execute(args, 480, cancel, progress, (fd,))
        if len(buf) % TILE.itemsize or len(buf) > 54000*TILE.itemsize:
            return None
        data = np.frombuffer(buf, dtype=TILE)
        # Some movies begin with an empty edit. AVFoundation can insert a
        # zero-time preroll image. Keep the stream origin from the demuxer.
        if start > offset:
            data = data[data['seconds'] >= start-offset-1.e-6]
        t = data['seconds'].copy()
        if (len(t) < 2 or not np.isfinite(t).all() or t[0] < 0 or t[-1] >= seconds
                or np.any(np.diff(t) <= 0) or t[0] > max(0., start-offset) + .25
                or t[-1] < min(seconds, start+duration-offset)-.30):
            return None
        return data['luma'], t
    except (OSError, ValueError, KeyError, TypeError):
        return None
    finally:
        if opened is not None:
            opened.close()


if __name__ == '__main__' and sys.argv[1:] == ['--build']:
    build()
