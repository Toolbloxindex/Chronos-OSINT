"""One-second data from Fraunhofer ISE Energy-Charts (Freiburg).
Cache UTC days. Honor a three-day range and at most two requests per minute."""
from grids import DATA,BAD,save_month,month_len
import numpy as np,datetime as dt, json,subprocess,time,calendar,tempfile,re,sys
def backfill(first='2024-01-01',last=None):
    today=dt.datetime.now(dt.timezone.utc).date()
    lo=max(dt.date.fromisoformat(first),dt.date(2022,5,1))
    hi=min(today,dt.date.fromisoformat(last) if last else today)
    cache=DATA/'fraunhofer'
    cache.mkdir(parents=True,exist_ok=True)
    file=cache/'last_request'
    while hi>lo:
        start=max(lo,hi-dt.timedelta(days=3))
        days=[start+dt.timedelta(days=i) for i in range((hi-start).days)]
        if all((cache/f'{d}.npz').exists() for d in days):
            hi=start
            continue
        def stamp(d):return str(int(calendar.timegm(d.timetuple())))
        url=f'https://api.energy-charts.info/frequency?start={stamp(start)}&end={int(stamp(hi))-1}'
        for attempt in range(3):
            last_time=float(file.read_text()) if file.exists() else 0
            time.sleep(max(0,last_time+32-time.time()))
            file.write_text(str(time.time()))
            with tempfile.TemporaryFile() as f:
                p=subprocess.run(['curl','-LsS','-D','-','--compressed','--max-time','90',url],stdout=f)
                f.seek(0)
                data=f.read()
            if p.returncode==0 and b'{"unix_seconds"' in data:break
            wait=re.search(rb'(?i)retry-after: *(\d+)',data[:3200])
            if wait:time.sleep(int(wait[1])+1)
            elif b' 400 ' in data[:512]:raise ValueError(data[-190:])
            else:time.sleep(65)
        else:raise RuntimeError('No data. Restart to resume.')
        a=json.loads(data[data.index(b'{"unix_seconds"'):])
        sec=np.array(a['unix_seconds'],dtype=np.int64)-int(stamp(start))
        val=np.array(a['data'],dtype=float)
        arr=np.full(86400*len(days),BAD,dtype=np.int16)
        keep=(sec>=0)&(sec<len(arr))&(abs(val-50)<=.5)
        arr[sec[keep]]=np.rint((val[keep]-50)*1000).astype('i2')
        for d,y in zip(days,arr.reshape(-1,86400)):
            path=cache/f'{d}.npz'
            if not (y!=BAD).any() or path.exists():continue
            with path.with_suffix('.tmp').open('wb') as f:np.savez_compressed(f,y=y,source=url,valid=(y!=BAD).sum())
            path.with_suffix('.tmp').replace(path)
        print(start,hi,'valid',int(keep.sum()),flush=True)
        hi=start
if __name__=='__main__':backfill(*sys.argv[1:])
