"""Prepare anonymous luma observations from the ADVIO iPhone research set.

Cortés, Solin, Rahtu & Kannala, 2018. https://doi.org/10.5281/zenodo.1476931
CC BY-NC 4.0. Original MOVs stay out of distribution. Only the normal
decoder PTS enter the experiment. No location or IMU data are read.
"""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from time import sleep
import zipfile

import numpy as np

from capture import decode, describe, source

MANIFEST = json.loads(Path(__file__).with_name('advio.json').read_text())
DEVELOPMENT = (1, 7, 11, 13, 16)
INDOOR = tuple(i for i in range(1,20) if i not in DEVELOPMENT)
OUTDOOR = (20, 21, 22, 23)
BASE = Path(__file__).resolve().parents[1]/'research/advio'


def get_label(stream):
    # Private to the evaluator. Stored separately from the signal array.
    opts, uri, fds = source(stream)
    response = subprocess.check_output(['ffprobe','-v','error', *opts, '-show_entries',
        'format_tags=creation_time', '-of','json', uri], timeout=30, pass_fds=fds)
    return json.loads(response)['format'].get('tags',{}).get('creation_time')


def extract(root, path, i):
    row = MANIFEST['files'][path.name]
    with path.open('rb') as f:
        if path.stat().st_size != row['size'] or file_digest(f,'md5').hexdigest() != row['md5']:
            raise ValueError(f'Checksum failed for {path.name}')
    with zipfile.ZipFile(path) as archive, tempfile.TemporaryFile(dir=root) as movie:
        item = archive.getinfo(f'advio-{i:02}/iphone/frames.mov')
        if not 0 < item.file_size < 380_000_000 or item.file_size+2_700_000_000 > shutil.disk_usage(root).free:
            raise OSError('Not enough room for movie')
        with archive.open(item) as src:
            shutil.copyfileobj(src, movie, 1024*1024)
        movie.flush()
        movie.seek(0)
        sha = file_digest(movie,'sha256').hexdigest()
        streams, duration = describe(movie)
        v = streams['video']
        a,t = decode(movie, v, 0, 180)
        label = get_label(movie)
    fps = (len(t)-1)/(t[-1]-t[0])
    if not (a.shape[0] == len(t) and t[-1]+.5 >= min(180,duration) and 45 < fps < 65):
        raise ValueError('Unexpected frame count')
    result = root/f'A{i:02}.npz'
    with result.with_suffix('.tmp').open('wb') as f:
        np.savez(f,a=a,t=t,duration=duration)
    meta = dict(id=i,source=path.name,movie_sha256=sha,frames=len(t),duration=duration,
                movie_creation_utc=label, fps=fps,source_doi=MANIFEST['doi'])
    result.with_suffix('.json').write_text(json.dumps(meta,indent=2)+'\n')
    result.with_suffix('.tmp').replace(result)
    print(f'{result.stem} {len(t)} frames, {duration:.3f} s, {fps:.3f} fps',flush=True)


def prepare(i,root=BASE,local=None):
    if not 1<=i<=23:
        raise ValueError('ADVIO IDs range from 1 to 23')
    root.mkdir(parents=True,exist_ok=True)
    name = f'advio-{i:02}.zip'
    if (root/f'A{i:02}.npz').is_file():
        return
    if local and (local/name).is_file():
        extract(root,local/name,i)
        return
    limit = MANIFEST['files'][name]['size']
    if shutil.disk_usage(root).free < limit*2+2_730_000_000:
        raise OSError('Insufficient free space')
    print('Preparing',name,flush=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        path = Path(tmp)/name
        subprocess.run(['curl','-fsSL','--proto','=https','--retry','2',
            '--max-time','450','--max-filesize',str(limit),
            f'https://zenodo.org/records/{MANIFEST["record"]}/files/{name}?download=1',
            '-o',str(path)],check=True)
        extract(root,path,i)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('ids',type=int,nargs='*')
    p.add_argument('--root',type=Path,default=BASE)
    p.add_argument('--local',type=Path)
    p.add_argument('--group',choices=['dev','movement','outside'],default='dev')
    args=p.parse_args()
    ids=args.ids or {'dev':DEVELOPMENT,'movement':INDOOR,'outside':OUTDOOR}[args.group]
    for j,i in enumerate(ids):
        if j: sleep(3)
        prepare(i,args.root,args.local)
