"""Read local OpenENF archives or Korean research logs. No network access."""
from pathlib import Path
from datetime import datetime, timedelta, timezone
import json
import pickletools

import numpy as np
from scipy import ndimage as ndi

DAYS = ("20210917", "20210919", "20210921", "20210923", "20210925")
DEFAULT = Path.home() / "Downloads"
NAMES = {"gb": "GB_50_2014-2021.freqdb", "de": "DE_50_2010-2021.freq.freqdb"}


def read_logger(path):
    # Numpy object arrays contain Python pickle. Never construct the objects.
    with path.open('rb') as f:
        if np.lib.format.read_magic(f) != (1, 0):
            raise ValueError("Unexpected logger format")
        shape, _, _ = np.lib.format.read_array_header_1_0(f)
        if len(shape) != 2 or shape[1] != 2 or not (1 <= shape[0] <= 900000):
            raise ValueError("Unexpected logger dimensions")
        values, times = [], bytearray()
        for opcode, arg, _ in pickletools.genops(f):
            if opcode.name == "BINFLOAT":
                values.append(arg)
            if opcode.name == "SHORT_BINBYTES" and len(arg) == 10:
                times.extend(arg)
    if len(values) != shape[0] or len(times) != 10*shape[0]:
        raise ValueError("Incomplete logger data")
    parts = np.frombuffer(times, 'u1').reshape(-1, 10).astype(np.int32)
    day = datetime.strptime(path.name[:8], "%Y%m%d")
    if not np.all(parts[:, :4] == [day.year//256, day.year%256, day.month, day.day]):
        raise ValueError("Unexpected reference dates")
    t = parts[:, 4]*3600 + parts[:, 5]*60 + parts[:, 6] + parts[:, 7:] @ np.array([65536, 256, 1])*1e-6
    if np.any(np.diff(t) <= 0):
        raise ValueError("Unexpected logger clock order")
    return t, np.asarray(values)


def korean(root, cache=None):
    """Run on the five published days. Returned time is local in Korea."""
    for day in DAYS:
        src = root / (day + ".enf_ref_day.npy")
        saved = cache / (day + ".npz") if cache else None
        if saved and saved.exists():
            with np.load(saved, allow_pickle=False) as a:
                t, y = a["t"], a["y"]
        else:
            t, y = read_logger(src)
            if saved:
                cache.mkdir(exist_ok=True, parents=True)
                np.savez(saved, t=t, y=y)
        u = np.arange(864000)*0.1
        series = np.interp(u, t, y - 60) * 1000
        data = ndi.gaussian_filter1d(series, 10)[::10]
        # At most 4.31 s of interpolation in the five research days.
        bad = (~np.isfinite(data)) | (np.abs(data)>500)
        yield datetime.strptime(day, "%Y%m%d"), data, bad


def open_db(path, key):
    with path.open("rb") as f:
        raw = f.read(1024)
    head, sep, _ = raw.partition(b"\r"*5)
    if not sep or (path.stat().st_size-len(head)-5)%2:
        raise ValueError("Unexpected OpenENF header or file length")
    desc = json.loads(head)
    if desc['gridId'] != key.upper() or desc['baseFrequency'] != 50:
        raise ValueError("Mismatched grid or frequency")
    start = datetime.fromtimestamp(desc['startDate'], timezone.utc).replace(tzinfo=None)
    data = np.memmap(path, mode="r", offset=len(head)+5, dtype="<i2")
    return start, data


from grids import DATA, BAD, month_len
EUROPE = ('de','gb','nordic','ie')
NORTH_AMERICA = ('ei','we','tx','qc')
GROUPS = {'eu':EUROPE, 'na':NORTH_AMERICA}
GRIDS={'de':'Continental Europe','gb':'Great Britain','nordic':'Nordic grid',
       'ie':'Island of Ireland','kr':'Korea · five study days',
       'ei':'Eastern Interconnection','we':'Western Interconnection',
       'tx':'Texas · ERCOT','qc':'Québec',
       'mx':'Mexico · Acoculco study'}

def nominal(key):
    return 60 if key in ('na','kr','mx',*NORTH_AMERICA) else 50

def locations(root,key):
    root=Path(root)
    base=root if root!=DEFAULT else DATA
    legacy=root / NAMES[key] if key in NAMES else None
    if legacy and not legacy.exists() and root==DEFAULT:
        legacy=base/NAMES[key]
    return base,legacy

def months(key,root=DEFAULT,*,supplements=True):
    base,path=locations(root,key)
    legacy=None
    dates=set()
    if path and path.is_file():
        start,raw=open_db(path,key)
        end=min(start+timedelta(seconds=len(raw)),datetime(2022,1,1) if key=='gb' else datetime(2020,12,31,23))
        legacy=start,end,raw
        d=max(start,datetime(2010,1,1)).replace(day=1,hour=0,minute=0,second=0)
        while d<end:
            dates.add(d)
            d=(d+timedelta(days=32)).replace(day=1)
    for p in (base/key).glob('????-??.npz'):
        dates.add(datetime.strptime(p.stem,'%Y-%m'))
    detailed = {}
    if supplements and key in ('nordic','ie'):
        for p in (base/'precision'/key).glob('????-??.npz'):
            detailed[datetime.strptime(p.stem,'%Y-%m')]=p
        dates.update(detailed)
    days={}
    if key=='de':
        for p in (base/'fraunhofer').glob('????-??-??.npz'):
            d=datetime.strptime(p.stem,'%Y-%m-%d')
            days.setdefault(d.replace(day=1),[]).append((d.day,p))
        if supplements:
            for p in (base/'weti').glob('????-??.npz'):
                d=datetime.strptime(p.stem,'%Y-%m')
                days.setdefault(d,[]).append((0,p))
        dates.update(days)
    for current in sorted(dates):
        month=detailed.get(current,base/key/(current.strftime('%Y-%m')+'.npz'))
        yield current,legacy,month,days.get(current,[])

def segment(d,legacy,month,days):
    n=month_len(d.year,d.month)
    data=np.full(n,BAD,dtype='i2')
    if legacy is not None:
        a,b,v=legacy
        left=max(a,d)
        right=min(b,d+timedelta(seconds=n))
        t=int((right-left).total_seconds())
        if t>0:
            s=int((left-a).total_seconds())
            x=int((left-d).total_seconds())
            data[x:x+t]=v[s:s+t]
    if month.exists():
        with np.load(month,allow_pickle=False) as z:y=z['y']
        if y.shape!=data.shape:raise ValueError('Reference month length mismatch')
        use=(y!=BAD)
        data[use]=y[use]
    # Freiburg's one-second clock is primary throughout its measured
    # period. In the 717 comparable days the processed monthly series
    # follows it by 2–5 seconds, and has many repeated samples. Allow
    # long holes to use the monthly source, but never let a candidate
    # span the change of clocks. A one-second hole stays a hole.
    overlap = month.exists() and any(day for day, _ in days)
    preferred = np.zeros(n, bool) if overlap else None
    for day,p in sorted(days):
        with np.load(p,allow_pickle=False) as z:y=z['y']
        if day==0:
            if y.shape!=data.shape:raise ValueError('Supplement length mismatch')
            use=((data < -500)|(data > 500)) & (y >= -500) & (y <= 500)
            data[use]=y[use]
            continue
        if y.shape!=(86400,):raise ValueError('Reference day length mismatch')
        region=slice(86400*(day-1),86400*day)
        part=data[region]
        use=(y>=-500)&(y<=500)
        part[use]=y[use]
        if preferred is not None:
            preferred[region]=use
    if preferred is not None and preferred.any():
        # Mask only the backup side of each change. Include the
        # boundaries so a run cannot straddle a change at midnight.
        switches = np.flatnonzero(preferred[1:] != preferred[:-1])
        data[switches+preferred[switches].astype(int)]=BAD
        if not preferred[0] or d==datetime(2022,5,1):
            data[0]=BAD
        if not preferred[-1]:
            data[-1]=BAD
    return data

def european(root,key):
    """UTC months. Only trusted, measured seconds. Never span gaps or month boundaries."""
    found=False
    for d,legacy,month,days in months(key,root):
        raw=segment(d,legacy,month,days)
        invalid=(raw<-500)|(raw>500)
        if invalid.all():continue
        found=True
        raw[invalid]=0
        yield d,ndi.gaussian_filter1d(raw.astype(np.float32),1),ndi.maximum_filter1d(invalid,9) if invalid.any() else invalid
    if not found: raise ValueError('No references for this grid. Install data first.')

def chunks(grid, root=DEFAULT, cache=None):
    if grid=='kr':yield from korean(root,cache)
    elif grid in GRIDS:yield from european(root,grid)
    else: raise ValueError('Unknown grid')
