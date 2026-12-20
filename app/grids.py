"""Install time-indexed public reference measurements. No recordings leave the host."""
import calendar,datetime as dt, json,io,zipfile,subprocess,re,shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
DATA=Path(__file__).resolve().parents[1]/'data'
BAD=-32768
NESO='https://api.neso.energy/api/3/action/package_show?id=system-frequency-data'
def fetch(url,timeout=240):
    if not url.startswith('https://'): raise ValueError(url)
    return subprocess.check_output(['curl','-fsSL','--compressed','--proto','=https','--retry','2','--max-time',str(timeout),url],timeout=timeout*3+30)
def month_len(yr,mo):
    return calendar.monthrange(yr,mo)[1]*86400
def save_month(grid,t,arr,source,folder=DATA):
    assert arr.ndim==1 and len(arr)==month_len(t.year,t.month)
    target=folder/grid/(t.strftime('%Y-%m')+'.npz')
    target.parent.mkdir(exist_ok=True,parents=True)
    if shutil.disk_usage(target.parent).free<2_000_000_000:raise OSError('Low disk space')
    with target.with_suffix('.tmp').open('wb') as f:
        np.savez_compressed(f,y=arr.astype('<i2'),source=source,valid=np.count_nonzero(arr!=BAD))
    target.with_suffix('.tmp').replace(target)
    print(grid,t.strftime('%Y-%m'),round((arr!=BAD).mean()*100,3),flush=True)
def neso_month(row):
    url=row['url']
    y,m=map(int,re.search(r'(20\d\d)-(\d+)\.',url).groups())
    target=DATA/'gb'/f'{y}-{m:02}.npz'
    if target.exists():return
    if not url.startswith('https://api.neso.energy/dataset/'):raise ValueError('Unexpected URL')
    raw=fetch(url)
    if raw.startswith(b'PK'):
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            name=next(n for n in z.namelist() if n.lower().endswith('.csv') and not n.startswith('__'))
            if z.getinfo(name).file_size>155_000_000:raise ValueError('CSV too large')
            raw=z.read(name)
    dtm=dt.datetime(y,m,1)
    times=np.full(month_len(y,m),BAD,dtype=np.int16)
    a=np.loadtxt(io.BytesIO(raw.replace(b'"',b'')),delimiter=',',dtype=[('t','S22'),('v','f8')],skiprows=1,usecols=(0,1))
    idx=a['t'].astype('datetime64[s]').astype('int64')-calendar.timegm(dtm.timetuple())
    keep=(idx>=0)&(idx<len(times))&(abs(a['v']-50)<=.5)
    times[idx[keep]]=np.rint((a['v'][keep]-50)*1000).astype('i2')
    if np.mean(times!=BAD)<.1: raise ValueError('Mostly invalid month')
    save_month('gb',dtm,times,url)
def guarded(row):
    try:neso_month(row)
    except Exception as e: print('ERROR',row['url'],str(e)[:250],flush=True)
def gb(start='2022-01',workers=2):
    rows=json.loads(fetch(NESO))['result']['resources']
    todo=[]
    for row in rows:
        a=re.search(r'(20\d\d)-(\d+)\.',row['url'])
        if a and f'{a[1]}-{int(a[2]):02}'>=start: todo.append(row)
    with ThreadPoolExecutor(max_workers=workers) as pool:list(pool.map(guarded,todo[::-1]))
if __name__=='__main__':gb()
