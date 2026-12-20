"""Decode the public evaluation material with its actual presentation clock."""
import json, tempfile, shutil, zipfile, time, sys
from pathlib import Path
import numpy as np
from capture import describe,decode,FS
from archive import DEFAULT
from field import LABELS

def current(path):
    if not path.exists():
        return False
    with np.load(path,allow_pickle=False) as data:
        return 'x' not in data or int(data.get('fs',2400)) == FS

def collect(path,key,seconds,folder):
    out=folder/(key+'.npz')
    if current(out):return
    if shutil.disk_usage(folder).free < 2_300_000_000: raise RuntimeError('Low disk space')
    start=time.monotonic()
    info,duration=describe(path)
    data={'duration':duration,'fs':FS}
    if 'audio' in info:
        data['x']=decode(path,info['audio'],0,seconds)
    if 'video' in info:
        if out.exists():
            with np.load(out,allow_pickle=False) as old:
                a,t=old['a'],old['t']
        else:
            a,t=decode(path,info['video'],0,seconds)
        data['a'],data['t']=a,t
        assert t[-1]>min(seconds,duration)-.25
    with out.with_suffix('.tmp').open('wb') as f:np.savez(f,**data)
    out.with_suffix('.tmp').replace(out)
    print(key,'decoded in',round(time.monotonic()-start,1),'s, container',round(duration,3),
          's, audio',round(len(data.get('x',[]))/FS,2),
          'video',round(data.get('t',[-1])[-1],3),'frames',len(data.get('t',[])),flush=True)

def build(root,folder,mode):
    folder.mkdir(parents=True,exist_ok=True)
    if mode=='kr':
        with zipfile.ZipFile(DEFAULT/'video data.zip') as archive:
            for item in sorted(archive.infolist(),key=lambda i:(not i.filename.startswith(('data/iphone','data/zflip')),i.filename)):
                name=Path(item.filename).name
                if Path(name).suffix.lower() not in ('.mov','.mp4') or current(folder/(name+'.npz')):continue
                if not 0<item.file_size<=1_100_000_000:raise ValueError(name)
                if shutil.disk_usage(folder).free-item.file_size<2_400_000_000:raise RuntimeError('Low disk space')
                with tempfile.TemporaryDirectory(dir=folder) as td:
                    p=Path(td)/name
                    with archive.open(item) as src,p.open('wb') as dst:shutil.copyfileobj(src,dst,1024*1024)
                    collect(p,name,124,folder)
    if mode=='eu':
        collect(DEFAULT/'MOV2_20190508_200450A.mp4','mov2',648,folder)
        for key in LABELS:
            if current(folder/(key+'.npz')):
                continue
            p=next(p for p in root.glob(key+'.*') if p.suffix in ('.webm','.ogv','.mp3'))
            collect(p,key,480,folder)
if __name__=='__main__':
    for mode in sys.argv[1:]:build(Path('research'),Path('research/measurements'),mode)
