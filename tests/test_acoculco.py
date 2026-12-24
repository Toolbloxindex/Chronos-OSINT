"""Check the experimental Mexican sample without downloading the field survey."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import acoculco
from archive import GROUPS
from grids import BAD


class AcoculcoTests(unittest.TestCase):
    def test_carrier(self):
        t = np.arange(120*128)/128
        for delta in (-.027, .032):
            y = acoculco.estimate(np.cos(2*np.pi*(60+delta)*t))
            np.testing.assert_array_equal(np.rint(y[10:-10]), 1000*delta)

    def test_alignment_and_gaps(self):
        x = np.arange(80.)
        y = x[5:].copy()
        y[20] += 11
        first, values, _ = acoculco.combine((0, x), (5, y))
        self.assertEqual(first, 15)
        x[25] = BAD
        np.testing.assert_array_equal(values, x[15:-10])

    def test_study_coverage(self):
        self.assertNotIn('mx', GROUPS['na'])
        with np.load(ROOT / 'examples' / 'acoculco.npz', allow_pickle=False) as data:
            y = data['y'].reshape(31, 86400)
        self.assertTrue(np.all((y == BAD) | ((y >= -150) & (y <= 150))))
        counts = np.count_nonzero(y != BAD, axis=1)
        self.assertEqual({i+1: n for i, n in enumerate(counts) if n},
                         {9: 15769, 10: 56921, 13: 14809, 14: 56962, 17: 22547, 18: 50390})
