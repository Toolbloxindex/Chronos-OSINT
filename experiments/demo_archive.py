"""Build a small offline archive of the four example months.

May 2019 in continental Europe and March 2018 in Great Britain come
from the published Open-ENF files. The other months come from NESO and UCD.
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
    historical = {('de', '2019-05'), ('gb', '2018-03')}
    with tempfile.TemporaryDirectory() as work:
        root=Path(work)
        for key,month in [('de','2019-05'),('gb','2018-03'),('gb','2025-03'),('ie','2015-07')]:
            n=month_len(*map(int,month.split('-')))
            if (key,month) in historical:
                a,v=open_db(DEFAULT/NAMES[key],key)
                pos=parse_day(month+'-01')-epoch(a)
                y=v[pos:pos+n]
            else:
                y=np.load(DATA/key/(month+'.npz'),allow_pickle=False)['y']
            if len(y)!=n or np.count_nonzero(np.abs(y.astype(int))<500)<n*.1:
                raise ValueError(f'Incomplete practice month {month}.')
            (root/key).mkdir(exist_ok=True)
            np.savez(root/key/(month+'.npz'),y=y)
        bundle.pack(root,target,notes=DATA.parent/'SOURCES.md',replace=True)


if __name__=='__main__':
    make(DATA.parent/'examples'/'mini.grid')
