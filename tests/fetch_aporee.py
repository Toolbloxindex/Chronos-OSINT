"""Reproduce the numeric excerpts for the radio aporee field cohort.

Full public recordings are never bundled. See the individual credits,
recording dates and licence links in aporee.json. The archived recording
date is separate from the date of upload. Only the anonymous PCM samples
and elapsed duration reach the signal estimators. Local analysis only.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from urllib.parse import quote

import collect


def download(key, name, size, path):
    if (not re.fullmatch(r'aporee_\d+_\d+',key) or '/' in name or not name
            or not 1<=size<=350_000_000 or size+2_600_000_000>shutil.disk_usage(path.parent).free):
        raise ValueError('Check the archive item, audio file size and free space.')
    url = f'https://archive.org/download/{key}/{quote(name,safe="")}'
    subprocess.run(['curl','-LsSf','--proto','=https','--max-time','720',
                    '--max-filesize',str(size),'-A','ChronosENF/2.0 (public ENF research media)',
                    '-o',str(path),url],check=True)
    if path.stat().st_size != size:
        raise ValueError('Length mismatch for '+key)
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def measure(key,row,folder):
    folder.mkdir(exist_ok=True,parents=True)
    if collect.current(folder/(key+'.npz')):
        return False
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        path = Path(temp)/('recording'+Path(row['file']).suffix.lower())
        if download(key,row['file'],row['bytes'],path)!=row['sha256']:
            raise ValueError('Changed recording for '+key)
        collect.collect(path,key,180,folder)
    return True


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,default=Path('research/aporee'))
    p.add_argument('ids',nargs='*')
    args = p.parse_args()
    sources = json.loads(Path(__file__).with_name('aporee.json').read_text())
    for key in args.ids or sources:
        if measure(key,sources[key],args.folder):
            time.sleep(6)
