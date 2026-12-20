"""Lock primary predictions for the human-recorded European media.

Save the matcher fingerprint and reference revision before predictions.
Source IDs are reintroduced only after the numeric search is over. Keep
each group in a separate file for the independent scoring process.
"""
from pathlib import Path
import argparse
from datetime import datetime, timezone
import json
import hashlib
from time import monotonic

import accelerator
import natural


def signature(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def freeze(root,dest):
    files={}
    for sub,glob in [('app','*.py'),('native','*.cpp'),('native','*.mm'),('native','*.h'),
                     ('models','*.npz'),('tests','*.py')]:
        for path in sorted((natural.ROOT/sub).glob(glob)):
            files[str(path.relative_to(natural.ROOT))]=signature(path)
    policy=dict(primary='Full available beginning up to 180 seconds, 120 for surveillance cameras.',
                scope='All four European grids together, Auto. Individual channels and regions are secondary.',
                success='UTC calendar year and month plus grid, with abstentions in the denominator.',
                negatives='Omit the labeled UTC month before searching again for the primary excerpt.',
                interpretation='Labels are published or device dates. Count recordings and report related sources.',
                withholding='No group or source ID, label, name or recording metadata in the numeric lookup.')
    manifest=dict(frozen=datetime.now(timezone.utc).isoformat(),policy=policy,files=files,
                  volume_sha256=signature(root))
    path=dest/'protocol.json'
    if path.exists():
        old=json.loads(path.read_text())
        for key in ('policy','volume_sha256','files'):
            if old[key]!=manifest[key]:
                raise ValueError(f'Cannot mix revisions. {key} changed.')
    else:
        natural.write(path,manifest)


def run(groups,dest,root):
    start=monotonic()
    dest.mkdir(exist_ok=True,parents=True)
    freeze(root,dest)
    for group in groups:
        path=dest/(group+'.json')
        if path.exists():
            continue
        paths=natural.files(group)
        seconds=natural.lengths(group)[0]
        samples=[natural.observations(x,seconds) for x in paths]
        if not all(samples):
            raise ValueError('Missing a primary window.')
        print(group,len(paths),'measured',round(monotonic()-start,1),flush=True)
        try:
            rows=list(natural.search(samples,root=root))
        finally:
            accelerator.clear()
        natural.write(path,[dict(id=x.stem,group=group,requested=seconds,primary=True,**r)
                            for x,r in zip(paths,rows,strict=True)])
        print(group,len(rows),'locked',round(monotonic()-start,1),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('dest',type=Path)
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--groups',nargs='+',choices=natural.GROUPS,default=['commons','vision','handheld','outdoor'])
    run(**vars(p.parse_args()))
