"""Find recording offsets in the ENF-WHU day files using only voltage.

Build scoring labels separately from the query code. There are no calendar
dates in this set. A label is a day-file ID and sample offset.
"""
import json
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from fetch_whu import GROUPS
from rolling import scan

def frequency(file):
    z=np.load(file,allow_pickle=False)
    angle=np.angle(z[1:]*np.conj(z[:-1]))*10000/(2*np.pi)
    good=np.isfinite(angle)&(np.abs(angle)<250)
    times=np.arange(len(angle))
    y=np.interp(times,times[good],angle[good])
    return np.r_[y[0],y],np.r_[False,~good]

def labels(root):
    rows={}
    for n,tag in enumerate(GROUPS):
        d,m=frequency(root/'H1_ref_one_day'/f'{tag}_ref.npy')
        d=ndi.gaussian_filter1d(d,4.).astype('f')
        numbers=list(map(int,tag.split('-')))
        for i in range(numbers[0],numbers[-1]+1):
            v,mask=frequency(root/'H1_ref'/f'{i:03}_ref.npy')
            v=ndi.gaussian_filter1d(v,4.)
            # Correlate at tenth-second spacing using a shorter independent
            # voltage portion, then report full-trace fit and an alternative.
            length=min(1800,len(v)-100)
            sub=v[50:length+50]
            p,s,_=scan(d,np.zeros(len(d)+1,'i4'),sub,.02,0,100)
            choice=int(p[np.argmax(s)])
            other=float(np.max(s[np.abs(p-choice)>100]))
            j=choice-50
            a=max(0,-j)
            b=min(len(v),len(d)-j)
            fit=np.corrcoef(d[j+a:j+b],v[a:b])[0,1] if b>a+10 else 0
            found=dict(group=tag,index=n,seconds=j/10,peak=round(float(s.max()),6),
                       other=round(other,6),fit=round(float(fit),6),
                       split='development' if i<=42 else 'held-out')
            print(i,tag,j/10,found['peak'],found['other'],found['fit'],flush=True)
            rows[str(i)]=found
    return rows

if __name__=='__main__':
    root=Path('research/whu')
    (root/'truth.json').write_text(json.dumps(labels(root),indent=2))
