"""Audit historical data read from public FNET/GridEye gauges by nate-griff/enf.

This is a fixed historical research sample. No live polling. Numeric data in
the published CSVs come from plots. Their clocks are tied to the time the
plots were captured. Never label them GPS timing or precise timestamps.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from urllib.parse import quote

import numpy as np

from grids import DATA, BAD, save_month, month_len
from bank import parse_day, utc
from capture import FS, describe, decode


BASE = Path(__file__).resolve().parents[1]
CACHE = BASE/'research/gauge'
MANIFEST = json.loads(Path(__file__).with_name('gauge-sources.json').read_text())
NAMES = {'EI':'ei','ERCOT':'tx','Quebec':'qc','WECC':'we'}
REFERENCE = 'https://github.com/nate-griff/enf/tree/6c91f229ff76b3f95350c0ad2362f0246db83ea8/source_data/grid_data'


def checked(info, local=None):
    if not (info['path'].startswith(('source_data/grid_data/','sample_data/audio_samples/'))
            and 1000 < info['size'] <= 73_000_000 and '..' not in info['path']):
        raise ValueError('Invalid source')
    if local is None:
        url=MANIFEST['base']+quote(info['path'])
        if not url.startswith('https://raw.githubusercontent.com/nate-griff/enf/'):
            raise ValueError('Unknown data provider')
        raw=subprocess.check_output(['curl','-fsSL','--proto','=https','--max-time','210',
                                      '--max-filesize',str(info['size']),'--retry','2',url],timeout=680)
    else:
        raw=local.read_bytes()
    # Check that the bytes are the object identified by the public Git tree.
    check=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0',usedforsecurity=False)
    check.update(raw)
    if len(raw)!=info['size'] or check.hexdigest()!=info['sha']:
        raise ValueError('Published archive size or object ID does not match')
    return raw


def decode_gauge(raw,day):
    """Four contemporaneous published readings. No interpolation or clipping."""
    origin=parse_day(day)
    stream=io.BytesIO(raw)
    if stream.readline().strip()!=b'timestamp_utc,region,frequency_hz':
        raise ValueError('Unexpected public table format')
    names={k.encode():j for j,k in enumerate(NAMES)}
    xs=np.full((4,90000),BAD,dtype=np.int16)
    times=np.zeros(90000,dtype=np.int64)
    prev=b''
    n=0
    mask=0
    frac=0.
    excluded=0
    for line in stream:
        clock,name,val=line.strip().split(b',')
        if clock!=prev:
            if (n and mask!=15) or n>=len(times) or not clock.endswith(b'+00:00'):
                raise ValueError('Incomplete time series')
            dt=datetime.fromisoformat(clock.decode())
            stamp=dt.timestamp()
            ref=round(stamp)
            frac=max(frac,abs(stamp-ref))
            if not origin-1000 <= ref <= origin+87400:
                raise ValueError('Unexpected sample clock')
            if n>0 and ref<times[n-1]:
                raise ValueError('Time labels not increasing')
            times[n]=ref
            prev=clock
            mask=0
            n+=1
        j=names[name]
        if mask&(1<<j):
            raise ValueError('Duplicate gauge series')
        mask|=1<<j
        if val and abs(stamp-ref)<=.1:
            value=float(val)
            # Gauge vertical limits are 59.95 and 60.05 Hz. Exclude
            # saturated or clipped readings including a small guard.
            if 59.95015 < value < 60.04985:
                xs[j,n-1]=round(1000*(value-60))
            else:
                excluded+=1
    if mask!=15 or n<2:
        raise ValueError('Incomplete gauge samples')
    # A partial plot can have two estimates within one second at its
    # edge. Discard both at an ambiguous timestamp.
    rep = np.diff(times[:n])==0
    ok = ~(np.r_[False,rep] | np.r_[rep,False])
    ts = times[:n][ok]
    return ts,xs[:,:n][:,ok],dict(rows=n,max_rounding=frac,duplicate_rows=int(n-ok.sum()),
           boundary=excluded,start=int(ts[0]),end=int(ts[-1]),gaps=int(np.sum(np.diff(ts)!=1)))


def stage(key,folder,local=None):
    path=folder/(key+'.npz')
    if path.exists():
        return
    if shutil.disk_usage(folder).free < 2_500_000_000:
        raise OSError('Not enough disk space for research cache')
    raw=checked(MANIFEST['days'][key],local)
    t,y,info=decode_gauge(raw,key)
    with path.with_suffix('.tmp').open('wb') as f:
        np.savez_compressed(f,t=t,y=y,info=json.dumps(info))
    path.with_suffix('.tmp').replace(path)
    print(key,len(t),info['gaps'],'interval breaks,',info['boundary'],'at limits',
          np.sum(y!=BAD,axis=1).tolist(),flush=True)


def collect_audio(key,folder):
    """Public research signals only. Store a separate numbered local array."""
    names=list(MANIFEST['audio'])
    path=folder/f'probe-{names.index(key)+1}.npz'
    if path.exists():return
    with tempfile.TemporaryFile(dir=folder) as media:
        media.write(checked(MANIFEST['audio'][key]))
        media.flush()
        streams,duration=describe(media)
        x=decode(media,streams['audio'],0,900)
        if len(x)/FS < min(duration,900)-.6:
            raise ValueError('Incomplete audio sample')
    with path.with_suffix('.tmp').open('wb') as f:
        np.savez(f,x=x,fs=FS,duration=duration)
    path.with_suffix('.tmp').replace(path)
    print(path.stem,round(duration,3),x.shape,flush=True)


def axis_fix(g, raw):
    """Map the published gauge crop back to the ticks on the actual plot.

    On the 1600 x 1200 chart at https://fnetpublic.utk.edu/frequencygauge.html
    the horizontal lines at rows 40, 76, 112, 148, 184, 220 show a scale
    of 36 pixels per 20 mHz, centred at y=130 in each 300-row panel.
    The historical image reader rescaled rows 79..211 in the first
    panel and 78..211 in each subsequent panel to the whole ±50 mHz span.
    Geometry from the pinned reader and chart only. No microphone fits.
    Saturated samples and holes remain unavailable. Quantization is ±1 mHz.
    """
    top=79 if g=='ei' else 78
    y=top+(211-top)*(.5-raw.astype('f')*.01)
    return np.where(raw==BAD,BAD,np.rint((130-y)*(100/180))).astype(np.int16)


def assemble(folder,out,calibrate=True):
    days=sorted(MANIFEST['days'])
    first=datetime.fromisoformat(days[0]).replace(day=1,tzinfo=timezone.utc)
    last=datetime.fromisoformat(days[-1]).replace(day=1,tzinfo=timezone.utc)
    origin=int(first.timestamp())
    end=int(last.timestamp())+month_len(last.year,last.month)
    data=np.full((4,end-origin),BAD,dtype=np.int16)
    reject=np.zeros(data.shape,dtype=bool)
    stats=[]
    for key in days:
        with np.load(folder/(key+'.npz'),allow_pickle=False) as zs:
            t=zs['t']-origin
            values=zs['y']
            stats.append(dict(day=key,**json.loads(str(zs['info']))))
        indices=(t>=0)&(t<end-origin)
        t=t[indices]
        values=values[:,indices]
        if values.shape!=(4,len(t)) or not np.all(np.diff(t)>0):
            raise ValueError('Bad observation order')
        # A day file can begin before UTC midnight. Discard conflicting
        # duplicated seconds and keep a single value for agreeing copies.
        prev=data[:,t]
        keep=values!=BAD
        different=keep & (prev!=BAD) & (np.abs(prev.astype('i')-values)>2)
        reject[:,t]|=different
        data[:,t]=np.where((prev==BAD)&keep,values,prev)
    data[reject]=BAD
    result={}
    for k,g in enumerate(NAMES.values()):
        y=axis_fix(g,data[k]) if calibrate else data[k]
        ix=np.flatnonzero(y!=BAD)
        chunks=np.split(ix,np.flatnonzero(np.diff(ix)>1)+1)
        result[g]=dict(first=utc(origin+int(ix[0])).isoformat(),last=utc(origin+int(ix[-1])).isoformat(),
             seconds=len(ix),conflicts=int(reject[k].sum()),longest=max(map(len,chunks)),
             starts_120=sum(max(0,len(row)-119) for row in chunks))
        print(g,result[g],flush=True)
        a=origin
        while a<end:
            d=utc(a)
            n=month_len(d.year,d.month)
            block=y[a-origin:a-origin+n]
            if np.any(block!=BAD):
                save_month(g,d,block,REFERENCE,out)
            a+=n
    summary=dict(archive=REFERENCE,axis_correction=calibrate,details=stats,grids=result)
    (folder/'audit.json').write_text(json.dumps(summary,indent=2)+'\n')


def run():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,default=CACHE)
    p.add_argument('--days',nargs='*')
    p.add_argument('--audio',action='store_true')
    p.add_argument('--assemble',action='store_true')
    p.add_argument('--raw-axis',action='store_true',help='Reproduce the original scale for comparison')
    p.add_argument('--out',type=Path)
    opt=p.parse_args()
    opt.folder.mkdir(parents=True,exist_ok=True)
    if opt.days is not None:
        for i,k in enumerate(opt.days or sorted(MANIFEST['days'])):
            if i and not (opt.folder/(k+'.npz')).exists():
                time.sleep(2.)
            stage(k,opt.folder)
    if opt.audio:
        for i,k in enumerate(MANIFEST['audio']):
            if i:time.sleep(2.)
            collect_audio(k,opt.folder)
    if opt.assemble:
        assemble(opt.folder,opt.out or opt.folder/'archive',not opt.raw_axis)


if __name__=='__main__':
    run()
