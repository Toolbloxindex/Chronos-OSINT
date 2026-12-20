"""Build a small offline practice archive using three licensed sources.

The May 2019 continental measurements come only from the published
Open-ENF file. The other two calibration months come from NESO and UCD.
See SOURCES.md for attribution, terms, units and clock conventions.
"""
from pathlib import Path
import tempfile
import numpy as np
from archive import open_db, NAMES, DEFAULT
from grids import DATA
from bank import parse_day, epoch, month_len
import bundle


def make(target):
    a,v=open_db(DEFAULT/NAMES['de'],'de')
    with tempfile.TemporaryDirectory() as work:
        root=Path(work)
        for key,month in [('de','2019-05'),('gb','2025-03'),('ie','2015-07')]:
            n=month_len(*map(int,month.split('-')))
            if key=='de':
                pos=parse_day(month+'-01')-epoch(a)
                y=v[pos:pos+n]
            else:
                y=np.load(DATA/key/(month+'.npz'),allow_pickle=False)['y']
            if len(y)!=n or np.count_nonzero(np.abs(y.astype(int))<500)<n*.1:
                raise ValueError(f'Incomplete practice month {month}.')
            (root/key).mkdir()
            np.savez(root/key/(month+'.npz'),y=y)
        bundle.pack(root,target,notes=DATA.parent/'SOURCES.md',replace=True)


if __name__=='__main__':
    make(DATA.parent/'examples'/'mini.grid')
