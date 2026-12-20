"""Reproduce the phone benchmark and its missing-day control. No media sent anywhere."""
from pathlib import Path
import argparse
import csv
from datetime import datetime, timedelta
import shutil
import tempfile
import zipfile
import json

import numpy as np
from features import FS, estimates, decode, standard
from archive import chunks, DEFAULT
from checks import assess, decide
from match import search

FILES = ['iphone12pro_20210917_135800.mov', 'iphone12pro_20210917_155830.MP4',
         'zflip_20210921_122229.mp4','zflip_20210925_151340.mp4']


def tests(name,x,m,fps,refs):
    for n in (120,60,30,15):
        for j in range(0,120,n):
            left=round(j*fps)
            right=round((j+n)*fps)
            traces,diag=estimates(x[j*FS:(j+n)*FS],m[left:right],fps,60)
            ranked=search(traces,refs,skip=5+j)
            # Labels only enter the scoring and exclusion stages.
            truth=datetime.strptime(name.split('.')[0].split('_',1)[1],'%Y%m%d_%H%M%S')
            real,missing={},{}
            for mode,(peaks,count) in ranked.items():
                real[mode]=assess(traces[mode],peaks,diag,mode)
                excluded=[p for p in peaks if p[3].date()!=truth.date()]
                missing[mode]=assess(traces[mode],excluded,diag,mode)
            for mode in list(ranked)+['guarded']:
                key='auto' if mode=='guarded' else mode
                if mode=='guarded':
                    a=decide(real,diag)
                    b=decide(missing,diag)
                else:
                    a,b=real[mode],missing[mode]
                if 'candidate_start' not in a:
                    raise ValueError('Unexpected empty search')
                hit=abs((datetime.fromisoformat(a['candidate_start'])-truth).total_seconds())<=5
                yield dict(file=name,mode=mode,length_s=n,offset_s=j+2,label=str(truth),
                           top_match=a['candidate_start'],within_5s=int(hit),r=a['peak_r'],
                           margin=a['margin'],fine_r=a['fine_r'],verdict=a['verdict'],
                           excluded_top=b['candidate_start'],excluded_r=b['peak_r'],
                           excluded_verdict=b['verdict'],reasons=' | '.join(a['reasons']),
                           excluded_reasons=' | '.join(b['reasons']),used=diag['used'],
                           tone_db=diag['tone_contrast_db'],harmonic=diag['harmonic'],
                           av_agreement=diag['av_agreement'])


def benchmark(data,dest):
    dest.mkdir(parents=True,exist_ok=True)
    refs=list(chunks('kr',data,dest/'logger'))
    results=[]
    with zipfile.ZipFile(data/'video data.zip') as archive:
        for name in FILES:
            print('Reading',name,flush=True)
            item=archive.getinfo('data/'+name)
            if not (0<item.file_size<500_000_000):
                raise ValueError('Unexpected movie size')
            with tempfile.TemporaryDirectory(dir=dest) as td:
                path=Path(td)/name
                with archive.open(item) as source, path.open('wb') as out:
                    shutil.copyfileobj(source,out,1024*1024)
                x,_=decode(path,'audio',2,120)
                m,fps=decode(path,'video',2,120)
            results.extend(tests(name,x,m,fps,refs))
    with (dest/'phones.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=results[0])
        w.writeheader()
        w.writerows(results)
    for n in (120,60,30,15):
        for mode in ('audio','video','equal','auto','guarded'):
            r=[v for v in results if v['length_s']==n and v['mode']==mode]
            print(n,mode,'correct top',sum(v['within_5s'] for v in r),'of',len(r),
                  'kept',sum(v['verdict']=='candidate' for v in r),
                  'false on exclusions',sum(v['excluded_verdict']=='candidate' for v in r))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=DEFAULT)
    parser.add_argument('--dest',type=Path,required=True)
    args=parser.parse_args()
    benchmark(args.data,args.dest)
