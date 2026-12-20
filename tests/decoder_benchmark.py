"""Compare native and FFmpeg decoding on the same local source bytes.

Use --clip to supply the 24 s calibration film and --uhd for its 12 s 4K
10-bit derivative. --spanish and --phones name the licensed originals on
disk. Nothing is downloaded. Temporary uncompressed copies are anonymous.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
from unittest.mock import patch
import zipfile

import numpy as np

import apple
import capture


def bench(src, label, offset, seconds):
    stream = capture.describe(src)[0]['video']
    start = time.monotonic()
    hw = apple.frames(src, stream, offset, seconds, capture.execute)
    if hw is None:
        raise ValueError(f'Native decoder unavailable for {label} at {offset} s')
    t = time.monotonic()
    a, at = hw
    with patch.dict(os.environ, {'CHRONOS_SOFTWARE':'1'}):
        x, xt = capture.decode(src, stream, offset, seconds)
    stop = time.monotonic()
    err = float(np.max(abs(at-xt))) if len(xt) == len(at) else None
    diff = np.array_equal(a,x)
    record = dict(file=label, offset=offset, length=seconds, shape=list(x.shape),
        codec=stream['codec_name'], pixel_format=stream['pix_fmt'],
        frames_native=len(at), frames_ffmpeg=len(xt), width=stream['width'],
        height=stream['height'], time_native=round(t-start,4),
        time_software=round(stop-t,4), identical_tiles=diff,
        identical_pts=np.array_equal(at,xt), clock_error=err)
    print(label,offset,seconds,record['time_native'],record['time_software'],diff,err,flush=True)
    return record


def run(args):
    data = []
    for path in [args.uhd, args.clip, args.spanish]:
        if not path:
            continue
        with path.open('rb') as f:
            for i,n in ([(0,10),(2,9)] if path == args.uhd else [(0,120),(2,15)]):
                data.append(bench(f,path.name,i,n))
    if args.phones:
        with zipfile.ZipFile(args.phones) as archive:
            for item in sorted(archive.infolist(),key=lambda i:i.filename):
                if not item.filename.startswith(('data/iphone','data/zflip')):
                    continue
                if shutil.disk_usage('.').free-item.file_size < 2_570_000_000:
                    raise OSError('Insufficient space for temporary phone sample')
                with tempfile.TemporaryFile(dir='.') as f:
                    with archive.open(item) as src:
                        shutil.copyfileobj(src,f,1024*1024)
                    for i,n in [(0,124),(2,15),(47,30)]:
                        data.append(bench(f,Path(item.filename).name,i,n))
    if not data:
        raise ValueError('Specify at least one source')
    args.output.write_text(json.dumps(data,indent=2)+'\n')
    print(len(data), 'excerpts', sum(r['frames_ffmpeg'] for r in data), 'frames')
    for key in ('time_native','time_software'):
        print(key, round(sum(r[key] for r in data),4))
    if not all(r['identical_tiles'] and r['identical_pts'] for r in data):
        raise SystemExit('One or more decodes differ')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('uhd','clip','spanish','phones'):
        p.add_argument('--'+k,type=Path)
    p.add_argument('--output', type=Path, default=Path('decoder-benchmark.json'))
    run(p.parse_args())
