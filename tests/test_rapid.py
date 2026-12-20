"""Short-carrier evidence must require measured half-second structure."""
import unittest
from dataclasses import replace

import numpy as np
from scipy import ndimage as ndi

from capture import FS
import halves
import hum
import retrieve
import verdict


def example():
    rng = np.random.default_rng(3496)
    n = 12
    raw = np.cumsum(rng.integers(-4,5,(100,n)),axis=1).astype('i2')
    raw[0] = [-4,-3,-2,-1,0,1,1,1,2,2,1,-1]
    left = raw+rng.normal(0.,.75,raw.shape)
    right = 2*raw-left
    detail = halves.encode(raw,left,right,np.ones(raw.shape,bool))
    y = halves.decode(raw[0],detail[0])
    t = np.arange(n*FS)/FS
    f = np.interp(t,(np.arange(2*n)+.5)/2,y)
    phase = 2*np.pi*4*(50*t+np.cumsum(f)/(1000*FS))
    q = hum.estimate(np.cos(phase).astype('f'))
    p = retrieve.plan(q)
    refs = ndi.gaussian_filter1d(raw.astype(float),p.sigma,axis=1)[:,p.trim:-p.trim]
    # The first start has only a modest advantage on the initial scan.
    scores = -np.ones(len(raw))
    scores[0] = -.7
    return retrieve.Table(p,np.arange(len(raw))*120,scores,refs,1_400_000_000,raw,detail)


class ShortHum(unittest.TestCase):
    def test_smoothing_costs_independent_changes(self):
        q = example().plan.trace
        x = np.arange(300,dtype=float)
        narrow = retrieve.plan(replace(q,y=x,sigma=.56))
        wide = retrieve.plan(replace(q,y=x,sigma=.85))
        self.assertEqual(verdict.carrier_gaps(narrow),(1.05,1.50))
        self.assertEqual(verdict.carrier_gaps(wide),(1.35,1.95))
        broad = retrieve.plan(replace(q,y=np.arange(660,dtype=float),sigma=.85))
        self.assertEqual(verdict.carrier_gaps(broad),(.85,1.25))

    def test_quantized_interior_repeats(self):
        x = np.array([18,16,16,16,16,15,14,14,14,15,17,18,18,18,17,18,18,19])
        starts = 500_000_000
        self.assertGreater(retrieve.shape_budget(x,starts),0.)
        # A second occurrence differs by +1 mHz at every point except
        # the last. Its smoothed fit to the interior is nearly perfect.
        y = x.copy()+1
        y[-1] -= 1
        s = retrieve.carrier_checks(x,starts,y[1:-1],x[1:-1])
        self.assertLess(s['shape_budget'],0.)
        self.assertEqual(s['carrier_residual_mhz'],0.)

    def test_short_ramp_needs_quick_changes(self):
        tab = example()
        m = retrieve.ranked(tab)
        q = np.linspace(-40,40,28)
        v = q+np.sin(np.arange(28)*1.8)
        self.assertGreater(np.corrcoef(q,v)[0,1],.999)
        s = retrieve.carrier_checks(np.arange(30),1000,q,v)
        self.assertGreater(s['carrier_residual_mhz'],.60)
        m['stats']['carrier_residual_mhz'] = s['carrier_residual_mhz']
        self.assertIn(verdict.MULTISCALE, verdict.checks(m)[0])

    def test_two_bandwidths(self):
        tab = example()
        self.assertIsNotNone(tab.plan.trace.rapid)
        m = retrieve.ranked(tab)
        self.assertEqual(m['start'],0.)
        self.assertLess(m['stats']['shape_budget'],0.)
        self.assertTrue(verdict.rapid_supported(m),str(m['stats']))
        self.assertEqual(verdict.checks(m)[0],[])
        for key,bad in [('detail_budget',0.),('rapid_shift_delta',.15),
                        ('rapid_margin',.45),('rapid_gain',.10),('detail_gain',.10)]:
            s = dict(m['stats'])
            s[key] = bad
            self.assertIn(verdict.REPEATS,verdict.checks(dict(m,stats=s))[0])

    def test_missing_half_and_repeat(self):
        tab = example()
        tab.detail[0,6] = 0
        self.assertNotIn('rapid_margin',retrieve.ranked(tab)['stats'])
        tab = example()
        for name in ('scores','refs','raw','detail'):
            v = getattr(tab,name)
            v[55] = v[0]
        m = retrieve.ranked(tab)
        self.assertFalse(verdict.rapid_supported(m))
        self.assertIn(verdict.OTHER,verdict.checks(m)[0])

    def test_no_invented_fast_trace(self):
        tab = example()
        q = replace(tab.plan.trace,rapid=None)
        tab.plan = replace(tab.plan,trace=q)
        self.assertNotIn('rapid_margin',retrieve.ranked(tab)['stats'])
        for n,s in [(90,0.),(122,.14),(250,.02)]:
            self.assertIsNone(hum.fast_carrier(np.ones(n),2,s))
