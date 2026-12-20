"""One-second reference import. Never interpolate clock changes or gaps."""
from grids import DATA,BAD,save_month,month_len,fetch
import calendar,datetime as dt, json,io,zipfile,subprocess,re,shutil,tempfile,sys
from pathlib import Path
import numpy as np
from zoneinfo import ZoneInfo
from functools import lru_cache

ZONES={'de':'Europe/Berlin','nordic':'Europe/Helsinki'}
def epoch(d):return calendar.timegm(d.timetuple())
@lru_cache(maxsize=24)
def hourmap(year,grid):
    # All local changes for these grids since 2010 are on hour boundaries.
    tz=ZoneInfo(ZONES[grid])
    hours=np.arange(370*24)
    start=dt.datetime(year,1,1)
    def offset(h,fold):
        d=(start+dt.timedelta(hours=int(h))).replace(tzinfo=tz,fold=fold)
        return int(d.utcoffset().total_seconds())
    return np.array([offset(h,0) if offset(h,0)==offset(h,1) else -1 for h in hours],dtype='i4')
def utc_seconds(stamps,year,grid):
    base=epoch(dt.datetime(year,1,1))
    hrs=(stamps-base)//3600
    off=hourmap(year,grid)[hrs.clip(0,8759+24)]
    return np.where((off>=0)&(hrs>=0)&(hrs<(366 if calendar.isleap(year) else 365)*24),stamps-off,0)
def convert(file,year,grid,source,month=1,span=12,folder=DATA):
    start=dt.datetime(year,month,1)
    b=epoch(start)-10800
    total=10800+sum(month_len(year,m) for m in range(month,month+span))
    y=np.full(total,BAD,dtype='i2')
    while True:
        import warnings
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',message='loadtxt: input contained no data')
            a=np.loadtxt(file,delimiter=',',dtype=[('t','S19'),('v','f8')],max_rows=600000,usecols=(0,1))
        if not a.size:break
        a=np.atleast_1d(a)
        ts=a['t'].astype('datetime64[s]').astype('i8')
        idx=utc_seconds(ts,year,grid)-b
        keep=(idx>=0)&(idx<total)&(np.abs(a['v']-50)<=.5)
        y[idx[keep]]=np.rint((a['v'][keep]-50)*1000).astype('i2')
    cur=(start-dt.timedelta(days=1)).replace(day=1)
    while epoch(cur)<b+total:
        n=month_len(cur.year,cur.month)
        i=epoch(cur)-b
        u=max(0,-i)
        v=min(n,total-i)
        if (y[i+u:i+v]!=BAD).any():
            path=folder/grid/(cur.strftime('%Y-%m')+'.npz')
            if path.exists():
                with np.load(path,allow_pickle=False) as saved:out=saved['y']
            else:out=np.full(n,BAD,dtype='i2')
            add=y[i+u:i+v]
            mask=add!=BAD
            out[u:v][mask]=add[mask]
            save_month(grid,cur,out,source,folder)
        cur+=dt.timedelta(seconds=n)
def zenodo(path):
    with zipfile.ZipFile(path) as z:
        for grid,name in [('de','TransnetBW'),('nordic','Fingrid')]:
            for year in (2023,2022,2021,2024,2020):
                k=f'Data_cleansed/{year}_cleansed/{name}/{year}.zip'
                with zipfile.ZipFile(io.BytesIO(z.read(k))) as sub, sub.open(f'{year}.csv') as f:
                    convert(f,year,grid,'https://doi.org/10.5281/zenodo.15784548')
def fingrid_links(page=None):
    """Fingrid uses several folder and filename conventions on its own index."""
    if page is None:
        page=fetch("https://data.fingrid.fi/en/datasets/339").decode("utf-8")
    paths=re.findall(r'"link":"(/files/339/[a-zA-Z0-9_/-]*([0-9]{4}-[0-9]{2})\.(?:7z|zip))"',page)
    return {key:'https://data.fingrid.fi'+link for link,key in paths}

def fingrid(y,m,path=None,links=None):
    tag=f'{y}-{m:02}'
    if links is None:links=fingrid_links()
    if tag not in links:raise ValueError('Month is absent from the Fingrid index')
    url=links[tag]
    if shutil.disk_usage(DATA).free<2_400_000_000:raise OSError('Low disk space')
    with tempfile.TemporaryDirectory() as tmp:
        if path is None:
            path=Path(tmp)/'n.7z'
            path.write_bytes(fetch(url))
        # Pass only whole-second observations to Python. bsdtar only writes to stdout.
        with subprocess.Popen(['bsdtar','-xOf',str(path)],stdout=subprocess.PIPE) as proc, tempfile.TemporaryFile() as output:
            subprocess.run(['grep','-aE',r'^[0-9]{4}-.{5} .{8}\.000,'],env={'LC_ALL':'C','PATH':'/usr/bin:/bin'},stdin=proc.stdout,stdout=output,check=True)
            if proc.wait()!=0 or output.tell()<10**6:raise ValueError('Incomplete Fingrid stream')
            output.seek(0)
            convert(output,y,'nordic',url,m,1)
if __name__=='__main__':
    if sys.argv[1]=='zenodo':zenodo(Path(sys.argv[2]))
    else:
        index=fingrid_links()
        for arg in sys.argv[1:]:
            y,m=map(int,arg.split('-'))
            try:fingrid(y,m,links=index)
            except Exception as e: print('ERROR',arg,str(e)[:190],flush=True)
