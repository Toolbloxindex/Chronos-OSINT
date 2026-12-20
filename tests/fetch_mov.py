"""Public ENF Moving Video Database. Save short numeric extracts only.

Samuel Fernández-Menduiña, Fernando Pérez-González. CC BY 4.0.
https://doi.org/10.5281/zenodo.3549379
Partial MP4 downloads cannot be checked against the full-file checksum.
Check byte ranges, duration and timestamps. Verify complete WAV checksums.
"""
from pathlib import Path
import tempfile
import hashlib
import json
import re
import shutil
import subprocess
import time

from collect import collect
from capture import describe

RECORD='https://zenodo.org/records/3549379'
PILOT='MOV2_20190508_200450A.mp4'

def fetch(url, byte_range=None):
    cmd=['curl','-fsSL','--max-time','120','--retry','2','--retry-delay','6',
         '--max-filesize','70000000']
    if byte_range:cmd+=['-r',f'{byte_range[0]}-{byte_range[1]-1}']
    result=subprocess.check_output([*cmd,url],timeout=400)
    if byte_range and len(result)!=byte_range[1]-byte_range[0]:
        raise ValueError('Partial response length mismatch')
    return result

def capture(meta,folder,seconds):
    name,size=meta['key'],meta['size']
    url=RECORD+'/files/'+name+'?download=1'
    if (folder/(name+'.npz')).is_file():return
    if not re.fullmatch(r'[0-9a-zA-Z_]+\.(?:mp4|wav)',name):
        raise ValueError('Unexpected file in manifest')
    if name.endswith('.wav'):
        path=folder/name
        if not path.is_file():
            buf=fetch(url)
            if len(buf)!=size or 'md5:'+hashlib.md5(buf).hexdigest()!=meta['checksum']:
                raise ValueError('Voltage checksum mismatch')
            path.write_bytes(buf)
        return
    if name==PILOT:return
    with tempfile.TemporaryDirectory(dir=folder) as td:
        tmp=Path(td)/'sample.mp4'
        step=2**21
        head=fetch(url,(0,step))
        with tmp.open('wb') as f:
            f.write(head)
            if b'moov' not in head[:1000]:
                f.seek(size-2*step)
                f.write(fetch(url,(size-2*step,size)))
        info,duration=describe(tmp)
        if duration<seconds or 'video' not in info:raise ValueError('Cannot read stream')
        cap=min(int(size*(seconds+12)/duration*1.08),size)
        print(name,round(duration,2),'s. Partial fetch',cap,flush=True)
        for attempt in range(3):
            if cap>1_250_000_000:raise ValueError('Partial fetch too large')
            if shutil.disk_usage(folder).free-cap<2_400_000_000:raise OSError('Low disk space')
            with tmp.open('r+b') as out:
                out.seek(step)
                while step<cap:
                    stop=min(cap,step+48*1024*1024)
                    out.write(fetch(url,(step,stop)))
                    step=stop
            try:
                collect(tmp,name,seconds,folder)
                return
            except (ValueError,AssertionError) as err:
                if attempt==2 or cap==size:raise
                cap=min(size,int(cap*1.35))
                print('More of the file required.',str(err),flush=True)

if __name__=='__main__':
    folder=Path('research/vigo')
    folder.mkdir(exist_ok=True,parents=True)
    src=folder/'source.json'
    if not src.is_file():src.write_bytes(fetch('https://zenodo.org/api/records/3549379'))
    records=json.loads(src.read_text())['files']
    for meta in sorted(records,key=lambda m:(not m['key'].endswith('.wav'), m['key'])):
        try:capture(meta,folder,126)
        except (ValueError,subprocess.SubprocessError,AssertionError) as e:
            print('ERROR',meta['key'],str(e)[:120],flush=True)
        time.sleep(2)
