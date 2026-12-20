"""A competing pitch must not count as several readings of the same line."""
import unittest

import numpy as np

import hum
import interference
import retrieve
from traces import Trace
import verdict


def candidate():
    n = 75
    x = np.arange(n*10)*.1
    t = Trace('audio',10*np.cos(.37*x),
              dict(db=12.,coherence=.65,harmonic=2,line_hz=100), np.ones(n), .8)
    s = dict(initial_gap=1.,initial_tail=1.4,strong_orders=4,carrier_energy=500.,
             secondary_energy=200.,frequency_margin=1.,phase_margin=.5,
             phase_deficit=.1,overtone_deficit=.1,clock_bias_mhz=2.,phase_loss=1.,
             phase_shift_s=.1,correlation=.99,changes=.9,halves=[.99,.98],
             bias=2.,variation=5.,fit=.5,gain=1.01,distinct=40,
             overtone_margin=65.,separation=.8,tail_gap=1.25)
    return dict(plan=retrieve.plan(t),stats=s,grid='gb',count=1_000_000_000)


class Recovery(unittest.TestCase):
    def test_competing_motor(self):
        x = np.arange(65)
        y = 5*np.sin(.18*x)+4*np.cos(.46*x)+.10*x-15
        _,b,h = interference.mixture(y,np.random.default_rng(2),0)
        q = hum.estimate(b)
        self.assertEqual(q.info.get('excluded_seed_hz'),h*50)
        self.assertGreater(np.corrcoef(y[3:-3],q.y[35:-30:10])[0,1],.97)
        self.assertGreaterEqual(hum.line_support(q.spectrum)[2],3)

    def test_dual_mono_counts_once(self):
        y = np.linspace(-12,10,800)
        h = np.arange(1,17)
        z = np.exp(2j*np.pi*((np.cumsum(y)-.5*y)/10000)[:,None]*h)
        z[:,1::3] = 0.
        p = hum.line_support(hum.confirmation(y,z,h))
        q = hum.line_support(hum.confirmation(y,z.repeat(2,axis=1),h.repeat(2)))
        self.assertEqual(p,q)
        self.assertEqual(p[3],11)
        self.assertEqual(hum.distinct_lines(hum.confirmation(
            y,z[:,0:1].repeat(4,axis=1),h[:1].repeat(4))),1)

    def test_short_single_tone_does_not_authorize_a_noisy_match(self):
        m = candidate()
        trace = m['plan'].trace
        trace.y = trace.y[:300]
        trace.info.update(supported_harmonics=1)
        m['stats'].update(separation=2.,tail_gap=2.5)
        self.assertIn(verdict.ONE_LINE,verdict.checks(m)[0])
        trace.info['supported_harmonics'] = 2
        self.assertNotIn(verdict.ONE_LINE,verdict.checks(m)[0])

    def test_two_distinct_lines_are_insufficient(self):
        x = np.arange(32*8000)/8000
        data = .01*np.sin(2*np.pi*100*x)+.4*np.sin(2*np.pi*150.4*x)
        self.assertNotIn('excluded_seed_hz',hum.estimate(data).info)

    def test_both_searches_must_agree(self):
        m = candidate()
        self.assertTrue(verdict.multiline_supported(m))
        self.assertFalse(verdict.checks(m)[0])
        for setting,bad in [('strong_orders',2),('initial_gap',.4),('initial_tail',1.),
                            ('frequency_margin',.45),('phase_deficit',1.),('phase_loss',65.),
                            ('overtone_margin',10.),
                            ('clock_bias_mhz',10.),('carrier_energy',12.),('secondary_energy',20.),
                            ('changes',.7),('halves',[.99,.7])]:
            self.assertFalse(verdict.multiline_supported(dict(m,stats=dict(m['stats'],**{setting:bad}))))
        for setting,bad in [('separation',.5),('tail_gap',.9)]:
            self.assertIn(verdict.OTHER,verdict.checks(dict(m,stats=dict(m['stats'],**{setting:bad})))[0])

    def test_extra_check_requires_region_and_margin(self):
        m = candidate()
        m['stats'].update(overtone_margin=13.,carrier_gap=7.,carrier_support=3.,carrier_deficit=0.)
        self.assertFalse(verdict.multiline_supported(m))
        m['grid'] = 'de'
        self.assertTrue(verdict.multiline_supported(m))
        m['stats']['carrier_gap'] = 1.
        self.assertFalse(verdict.multiline_supported(m))
        m['stats']['carrier_gap'] = 7.
        m['plan'].trace.info.update(harmonic=5,line_hz=300)
        self.assertFalse(verdict.multiline_supported(m))

    def test_overtone_gain_cannot_excuse_clock_slip(self):
        m = candidate()
        m['stats'].update(phase_weight=.55,clock_bias_mhz=5.5,phase_loss=74.,
                          overtone_margin=280.,frequency_margin=.55,
                          separation=1.09,tail_gap=1.34)
        self.assertIn(verdict.OTHER,verdict.checks(m)[0])
        m['stats']['clock_bias_mhz'] = .8
        self.assertIn(verdict.OTHER,verdict.checks(m)[0])
        m['stats']['phase_loss'] = 1.
        self.assertEqual(verdict.checks(m)[0],[])
