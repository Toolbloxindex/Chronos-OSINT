"""Half-second observations, clock transitions and independent fallbacks."""
from contextlib import redirect_stdout
from datetime import datetime
import io
from pathlib import Path
import sys
import tempfile
import threading
import unittest

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
from bank import blocks, epoch, DAY
from grids import BAD, month_len
from capture import Cancelled
from import_eu import utc_seconds
from traces import Trace
from finland_fine import reduce_ticks, EMPTY
import precision
import halves
import retrieve
import bundle


class PrecisionTest(unittest.TestCase):
    def test_all_codewords(self):
        code = np.arange(1,halves.MAXCODE+1,dtype='u1')
        base = np.arange(len(code),dtype='i2')-105
        z = halves.decode(base,code)
        got = halves.encode(base,z[::2],z[1::2],np.ones(len(code),bool))
        np.testing.assert_array_equal(got,code)
        np.testing.assert_array_equal(halves.decode(base,code*0),np.repeat(base,2))
        with self.assertRaises(ValueError):
            halves.decode(base,np.full_like(code,255))
        with self.assertRaises(ValueError):
            halves.decode(base,code[:-1])

    def test_missing_and_discontinuous_ticks(self):
        ticks = np.full((6,10),200,'i4')
        ticks[:,5:] = 400
        ticks[1,[1,5]] = EMPTY
        ticks[2,:2] = EMPTY
        ticks[3,:3] = EMPTY
        ticks[4,4] = -20500
        ticks[5,5:] = 2700
        y,d,first = reduce_ticks(ticks)
        np.testing.assert_array_equal(y,[3,3,3,BAD,BAD,14])
        np.testing.assert_array_equal(first,[2,2,BAD,BAD,2,2])
        np.testing.assert_array_equal(d!=0,[1,1,0,0,0,0])
        np.testing.assert_array_equal(halves.decode(y[:2],d[:2]),[2,4,2,4])

    def test_helsinki_skipped_and_repeated_hours(self):
        for month,day,offsets in [(3,31,[2,0,3]),(10,27,[3,0,2])]:
            local = np.array([epoch(datetime(2019,month,day,h)) for h in [2,3,4]])
            result = utc_seconds(local,2019,'nordic')
            expected = [t-3600*z if z else 0 for t,z in zip(local,offsets)]
            np.testing.assert_array_equal(result,expected)

    def test_repeat_screen(self):
        self.assertLess(retrieve.shape_budget(np.arange(18),1_300_000_000),0.)
        rich = np.array([3,5,0,9,21,18,14,9,10,8,7,0,3,12,11,9,13,10])
        self.assertGreater(retrieve.shape_budget(rich,1_300_000_000),0.)
        self.assertGreater(retrieve.shape_budget(rich,10000),
                           retrieve.shape_budget(rich,1_300_000_000))

    def test_boundary_and_sparse_lookup(self):
        # The retained start precedes the measured subclip by seven seconds.
        # The signature straddles both a day boundary and a month boundary.
        rng = np.random.default_rng(814190)
        base = np.rint(8*np.sin(np.arange(8192)*.27)+rng.normal(0,3,8192)).astype('i2')
        correction = rng.integers(-3,4,len(base))*.125
        delta = rng.integers(-6,7,len(base))*.125
        detail = halves.encode(base,base+correction-delta,base+correction+delta,np.ones(len(base),bool))
        start = epoch(datetime(2024,3,1))-12
        source = halves.decode(base,detail)
        dense = np.interp(np.arange(len(base)*10)/5-.4,np.arange(len(source)),source)
        q = ndi.gaussian_filter1d(dense,5.6)[(4096-12)*10:(4096+12)*10]
        trace = Trace('audio',q,dict(db=20.,coherence=.9),np.ones(24),.98,
                      start=7,sigma=.56,phasors=())
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            for m,portion,dst in [(2,slice(0,4096),slice(-4096,None)),
                                  (3,slice(4096,None),slice(None,4096))]:
                y = np.full(month_len(2024,m),BAD,'i2')
                code = np.zeros(len(y),'u1')
                y[dst],code[dst] = base[portion],detail[portion]
                precision.save('nordic',f'2024-{m:02}',y,code,{},folder)
                code[4097] = 100
                with self.assertRaises(ValueError):
                    precision.check(2024,m,y,code)
            archive = folder/'example.grid'
            with redirect_stdout(io.StringIO()):
                bundle.pack(folder,archive)
            self.assertEqual(bundle.verify(archive),60*DAY)
            for path in [folder,archive]:
                with self.subTest(path=path):
                    items = list(blocks('nordic',path))
                    self.assertTrue(all(b.has_detail for b in items))
                    self.assertEqual(set(items[0].detail([28])),{28})
                    tab = retrieve.search_grid({'q':trace},'nordic',path,start-3000,start+3000,
                                               workers=1)['q']
                    match = retrieve.ranked(tab)
                    self.assertEqual(match['start'], start-7)
                    self.assertEqual(match['stats']['alignment_step_s'],.5)
                    which = np.flatnonzero(tab.starts==start-7)
                    short = tab.filter(which)
                    np.testing.assert_array_equal(short.detail[0],detail[4096-12:4096+12])
                    short.detail[0,2]=0
                    self.assertNotIn('alignment_step_s',retrieve.ranked(short)['stats'])
                    old = tab.filter([1])
                    old.detail = None
                    old.merge(short)
                    self.assertTrue(np.all(old.detail[0]==0))
                    np.testing.assert_array_equal(old.detail[1:],short.detail)
                    interrupted = threading.Event()
                    interrupted.set()
                    with self.assertRaises(Cancelled):
                        retrieve.load_detail(items,{'q':tab},interrupted)
            bundle.open_volume(archive).file.close()


if __name__ == '__main__':
    unittest.main()
