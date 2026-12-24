"""Historical FNET display conversion and approximate-time behavior."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
from archive import GRIDS, GROUPS, nominal
import gauge
from grids import BAD
import instrument
from traces import Trace


class GaugeTests(unittest.TestCase):
    def test_graph_axis(self):
        for g in GROUPS['na']:
            points = np.array([-50,-30,0,20,45,BAD],dtype='i2')
            fixed = gauge.axis_fix(g,points)
            self.assertEqual(fixed.dtype,points.dtype)
            self.assertEqual(fixed[-1],BAD)
            # The top of the usable crop is near the actual +30 mHz
            # horizontal line. The middle of this crop is below zero.
            np.testing.assert_array_equal(fixed[:3],[-45,-30,-8])
            self.assertTrue(abs(fixed[3]-6)<=1)
            self.assertTrue(abs(fixed[4]-25)<=1)

    def test_gap_and_saturation(self):
        raw = 'timestamp_utc,region,frequency_hz\n'
        for sec, row in [('00.01',[60,60.05,59.95,60.01]),('01.02',[60]*4),('01.04',[60]*4),
                         ('03.00',[60.1,59.99,None,60])]:
            for label, x in zip(gauge.NAMES,row):
                raw+=f'2026-04-04 10:00:{sec}+00:00,{label},{x if x is not None else ""}\n'
        t, y, info = gauge.decode_gauge(raw.encode(),'2026-04-04')
        self.assertEqual(t[1]-t[0],3)
        self.assertEqual(info['boundary'],3)
        self.assertEqual(info['duplicate_rows'],2)
        np.testing.assert_array_equal(y, [[0,BAD],[BAD,-10],[BAD,BAD],[10,0]])
        with self.assertRaises(ValueError):
            gauge.decode_gauge(raw.replace('WECC','EI').encode(),'2026-04-04')

    def test_regions_and_approximate_clocks(self):
        trace=Trace('audio',np.arange(100.),{},np.ones(10),1.,start=12)
        for g in (*GRIDS,*GROUPS):
            self.assertEqual(instrument.parse_options({'grid':g})['grid'],g)
            self.assertEqual(nominal(g),60 if g in ('na','ei','we','tx','qc','kr','mx') else 50)
            self.assertEqual(instrument.approximate(g,86430,trace),g in ('ei','we','tx','qc','mx'))
        clock = [dict(start=86443,end=86483)]
        self.assertTrue(instrument.approximate('de',86430,trace,clock))
        self.assertFalse(instrument.approximate('de',86421,trace,clock))
        self.assertFalse(instrument.approximate('gb',86430,trace,clock))
        self.assertEqual(instrument.stamp(86380,True),'1970-01-02T00:00Z')


if __name__=='__main__':
    unittest.main()
