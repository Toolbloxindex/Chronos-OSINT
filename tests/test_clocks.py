"""A reference window never crosses a change in measurement clock."""
import sys
import tempfile
import unittest
from pathlib import Path
from datetime import datetime

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
from archive import segment
from bank import blocks
from grids import BAD


class ContinentalClockTest(unittest.TestCase):
    def test_primary_and_gaps(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root/'de').mkdir()
            (root/'fraunhofer').mkdir()
            month = root/'de/2022-05.npz'
            np.savez_compressed(month,y=np.full(31*86400,11,'i2'))
            a = np.full(86400,12,'i2')
            a[120:180] = BAD
            a[500] = BAD
            a[700] = 501
            a[900] = -501
            np.savez_compressed(root/'fraunhofer/2022-05-01.npz',y=a)
            b = np.full(86400,13,'i2')
            np.savez_compressed(root/'fraunhofer/2022-05-02.npz',y=b)
            block, = blocks('de',root)
            y = block.load()
            self.assertEqual(y[0],BAD)
            self.assertTrue(np.all(y[1:120]==12))
            self.assertTrue(np.all(y[[120,179,500,700,900,2*86400,-1]]==BAD))
            self.assertTrue(np.all(y[121:179]==11))
            self.assertTrue(np.all(y[86400:2*86400]==13))
            self.assertTrue(np.all(y[2*86400+1:-1]==11))
            self.assertEqual(y[86400-1],12)

    def test_no_clock_switch_without_daily_data(self):
        with tempfile.TemporaryDirectory() as td:
            month = Path(td)/'2022-05.npz'
            a = np.full(31*86400,7,'i2')
            np.savez_compressed(month,y=a)
            y = segment(datetime(2022,5,1),None,month,[])
            np.testing.assert_array_equal(y,a)

    def test_fill_only_supplement(self):
        with tempfile.TemporaryDirectory() as td:
            month = Path(td)/'2021-08.npz'
            backup = Path(td)/'secondary.npz'
            a = np.full(31*86400,10,'i2')
            a[2:17] = BAD
            np.savez_compressed(month,y=a)
            np.savez_compressed(backup,y=np.full_like(a,-9))
            y = segment(datetime(2021,8,1),None,month,[(0,backup)])
            a[2:17] = -9
            np.testing.assert_array_equal(y,a)


if __name__ == '__main__':
    unittest.main()
