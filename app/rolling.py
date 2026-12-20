"""Coarse retrieval using one correlation of levels and frequency changes.

A native implementation is optional. Build it with python3 app/rolling.py --build.
The NumPy/SciPy path defines the formula and serves as a tested fallback.
"""
from functools import lru_cache
import ctypes
from pathlib import Path
import os
import platform
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from scipy import signal

BASE=Path(__file__).resolve().parents[1]
SOURCE=BASE/'native'/'scan.cpp'
LIB=BASE/'native'/('scan-'+platform.machine()+('.dylib' if sys.platform=='darwin' else '.so'))

def build():
    compiler=shutil.which('clang++') or shutil.which('g++')
    if not compiler:
        raise FileNotFoundError('C++ compiler unavailable. Using NumPy.')
    with tempfile.TemporaryDirectory(dir=LIB.parent) as td:
        target=Path(td)/LIB.name
        extra = []
        if sys.platform == 'darwin' and platform.machine() == 'arm64':
            extra = ['-DCHRONOS_ACCELERATE', '-DACCELERATE_NEW_LAPACK', '-framework', 'Accelerate']
        subprocess.run([compiler,'-std=c++17','-O3','-ffp-contract=fast','-fPIC',
                       '-dynamiclib' if sys.platform=='darwin' else '-shared',
                        *extra, str(SOURCE),'-o',str(target)],check=True,timeout=80)
        target.replace(LIB)
    library.cache_clear()

@lru_cache(maxsize=1)
def library():
    if os.environ.get('CHRONOS_NUMPY') or not LIB.is_file():
        return None
    try:
        lib=ctypes.CDLL(str(LIB))
        lib.chronos_api_version.argtypes=[]
        lib.chronos_api_version.restype=ctypes.c_int
        if lib.chronos_api_version()!=2:
            return None
        def ptr(t):
            return np.ctypeslib.ndpointer(dtype=t,ndim=1,flags=('C_CONTIGUOUS','ALIGNED'))
        vi, vf, vu, vd = ptr(np.int32), ptr(np.float32), ptr(np.int16), ptr(np.float64)
        i,f,d=ctypes.c_int,ctypes.c_float,ctypes.c_double
        lib.prepare.argtypes=[vu,i,f,f,vf,vi]
        lib.prepare_fir.argtypes=[vu,i,vf,i,vf,vi]
        lib.search_variants.argtypes=[vf,i,vi,vf,i,d,i,i,vd,vd,d,vf,vi,i]
        lib.search_top.argtypes=lib.search_variants.argtypes+[i]
        lib.expand_delta.argtypes=[ptr(np.uint8),i,ptr(np.uint32),vu,i,vu]
        return lib
    except (OSError,AttributeError):
        return None

def prepare(raw, a=.225, b=.025, native=True):
    """Return smoothed mHz and a prefix count of missing measurements."""
    raw=np.ascontiguousarray(raw,dtype=np.int16)
    if raw.ndim!=1 or len(raw)<5:raise ValueError('Invalid reference dimensions.')
    x=np.empty(len(raw),np.float32)
    bad=np.empty(len(raw)+1,np.int32)
    if native and (lib:=library()):
        if lib.prepare(raw,len(x),a,b,x,bad):raise ValueError('Invalid reference.')
    else:
        invalid=(raw<-500)|(raw>500)
        bad[0]=0
        np.cumsum(invalid,dtype=np.int32,out=bad[1:])
        x[:]=np.where(invalid,0,raw)
        x[2:-2]=np.convolve(x,np.array([b,a,1-2*(a+b),a,b],np.float32),'valid')
        x[2:-2][bad[5:]!=bad[:-5]]=0
    return x,bad

def filtered(raw, taps, native=True):
    """Apply a symmetric low pass and form a cumulative gap counter."""
    raw = np.ascontiguousarray(raw, dtype=np.int16)
    taps = np.ascontiguousarray(taps, dtype=np.float32)
    if (raw.ndim != 1 or taps.ndim != 1 or not 3 <= taps.size <= 49 or
            taps.size % 2 == 0 or len(raw) < taps.size or not np.isfinite(taps).all()):
        raise ValueError('Invalid reference dimensions.')
    k = len(taps)//2
    x = np.empty(len(raw), np.float32)
    bad = np.empty(len(raw)+1, np.int32)
    if native and (lib := library()):
        if lib.prepare_fir(raw, len(x), taps, k, x, bad):
            raise ValueError('Invalid reference filter.')
    else:
        invalid = (raw < -500) | (raw > 500)
        bad[0] = 0
        np.cumsum(invalid, dtype=np.int32, out=bad[1:])
        x.fill(0)
        x[k:-k] = np.correlate(raw.astype('f'), taps, 'valid')
        x[k:-k][bad[taps.size:] != bad[:-taps.size]] = 0
    return x, bad


def kernel(query,alpha):
    q=np.asarray(query,dtype=np.float64)
    if q.ndim!=1 or q.size<3 or not np.isfinite(q).all() or alpha<0:
        raise ValueError('Invalid query.')
    q=q-q.mean()
    d=np.diff(q)
    energy=alpha*(q@q)+d@d
    if energy<1.e-10: raise ValueError('Too little signal variation.')
    dual=alpha*q
    dual[1:]+=d
    dual[:-1]-=d
    return (dual/np.sqrt(energy)).astype(np.float32)

def numpy_scores(x,bad,dual,alpha,guard,qenergy=0,mean=0,anchor=-1,direction=None):
    """Slow reference implementation for a full search."""
    w=len(dual)
    def window(v,k):
        s=np.r_[0.,np.cumsum(v,dtype=np.float64)]
        return s[k:]-s[:-k]
    z=x.astype(float)
    level=window(z*z,w)-window(z,w)**2/w
    energy=alpha*level+window(np.diff(z)**2,w-1)
    valid=(level>w*.04)&(energy>1e-6)
    if guard:
        valid[:guard]=False
        valid[-guard:]=False
        if w+2*guard<=len(x):
            valid[guard:-guard]&=bad[w+2*guard:]==bad[:-w-2*guard]
    else:
        valid&=bad[w:]==bad[:-w]
    score=signal.oaconvolve(z,dual[::-1].astype(float),mode='valid')
    if anchor<0:
        score[valid]/=np.sqrt(energy[valid])
    else:
        gap=window(z,w)/w-mean
        weight=anchor*alpha*w
        score=-(energy+qenergy-2*np.sqrt(qenergy)*score+weight*gap**2)/w
        if direction is not None:
            # Search the entire segment between early and late alignments.
            vector,power,slope,cross=direction
            dot=signal.oaconvolve(z,vector[::-1].astype(float),mode='valid')
            projection=np.sqrt(power)*dot-cross+gap*(weight*slope)
            curvature=max(1.e-10,power+weight*slope**2)
            step=np.clip(projection/curvature,-1.,1.)
            score+=step*(2*projection-step*curvature)/w
    score[~valid]=-1.e35
    return score.astype(np.float32),int(valid.sum())

def scan(x,bad,query,alpha=.12,guard=2,stride=16,native=True,anchor=-1,variants=(),
         limit=None,continuous=False):
    """Return one peak per stride or, with limit, only the best few peaks.

    The eligible count covers the entire search in either case. An invalid
    bin contains the sentinel position -1, even in a short list.
    """
    x=np.ascontiguousarray(x,dtype=np.float32)
    bad=np.ascontiguousarray(bad,dtype=np.int32)
    query=np.asarray(query,dtype=np.float64)
    if limit is not None and (not isinstance(limit,(int,np.integer)) or not 1<=limit<=1_000_000):
        raise ValueError('Invalid peak limit.')
    if len(variants) not in (0,2):
        raise ValueError('Provide a pair of alignment variants or none.')
    qs=np.stack((query,*variants)).astype(np.float64,copy=False)
    if continuous:
        if len(variants)!=2 or anchor<0:
            raise ValueError('Continuous alignment requires an absolute metric and two offsets.')
        # A first-order expansion around the central alignment. Account
        # for curvature by averaging the center over a uniform shift prior.
        # The next stage fits each candidate against the actual trajectory.
        center=qs[0]+.35*(.5*(qs[1]+qs[2])-qs[0])
        delta=.5*(qs[2]-qs[1])
        qs=np.stack((center,delta))
        if np.ptp(delta)<1.e-5 or np.ptp(center)<1.e-5:
            qs=query[None]
            continuous=False
    duals=np.stack([kernel(q,alpha) for q in qs])
    mu=qs.mean(1)
    qe=alpha*((qs-mu[:,None])**2).sum(1)+(np.diff(qs,axis=1)**2).sum(1)
    if continuous:
        cross=alpha*((qs[0]-mu[0])@(qs[1]-mu[1]))+np.diff(qs[0])@np.diff(qs[1])
        qe=np.append(qe,cross)
    if (x.ndim!=1 or bad.shape!=(len(x)+1,) or
        not isinstance(guard, (int, np.integer)) or not 0<=guard<=1000000 or
        not isinstance(stride, (int, np.integer)) or not 1<=stride<=1000000 or
        not np.isfinite(alpha) or not np.isfinite(anchor) or len(x) > 100_000_000):
        raise ValueError('Invalid scan geometry.')
    m=len(x)-len(query)+1
    if m<=0:return np.empty(0,np.int32),np.empty(0,np.float32),0
    size=(m+stride-1)//stride
    if native and (lib:=library()):
        keep=limit is not None and limit<size
        if keep:
            size=limit
        peaks=np.empty(size,np.float32)
        pos=np.empty(size,np.int32)
        args=(x,len(x),bad,duals.ravel(),len(query),alpha,guard,stride,qe,mu,anchor,peaks,pos,len(qs))
        count=lib.search_top(*args,size) if keep else lib.search_variants(*args)
        if count<0:raise ValueError('Search failed.')
    else:
        direction=(duals[1],qe[1],mu[1],qe[2]) if continuous else None
        scores,count=numpy_scores(x,bad,duals[0],alpha,guard,qe[0],mu[0],anchor,direction)
        if not continuous:
            for j in range(1,len(qs)):
                other,_=numpy_scores(x,bad,duals[j],alpha,guard,qe[j],mu[j],anchor)
                np.maximum(scores,other,out=scores)
        blocks=np.full(size*stride,-1.e35,dtype=np.float32)
        blocks[:m]=scores
        blocks=blocks.reshape(size,stride)
        local=blocks.argmax(axis=1)
        pos=(np.arange(size)*stride+local).astype(np.int32)
        peaks=blocks[np.arange(size),local]
        pos[peaks<-1.e34]=-1
        if limit is not None and limit<len(peaks):
            floor=np.partition(peaks,-limit)[-limit]
            head=np.flatnonzero(peaks>floor)
            ties=np.flatnonzero(peaks==floor)
            use=np.r_[head,ties[:limit-len(head)]]
            pos,peaks=pos[use],peaks[use]
    return pos,peaks,count

if __name__=='__main__':
    if sys.argv[1:]==['--build']:
        build()
    print('Chronos search engine', 'native' if library() else 'NumPy')
