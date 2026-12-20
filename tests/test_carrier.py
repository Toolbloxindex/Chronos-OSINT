"""Regional microphone evidence, opt-in thresholds and fail-closed cases."""
import unittest
from unittest.mock import patch

import numpy as np

import carrier_match
import hum
import retrieve
import verdict
from traces import Trace


def observation(n=65):
    rng = np.random.default_rng(42)
    raw = np.cumsum(rng.normal(size=(80,n))*1.6,axis=1)
    y = np.interp(np.arange(n*10)*.1+.05,np.arange(n)+.5,raw[0])
    phase = (np.cumsum(y)-.5*y)/10
    orders = np.array([4,8,14,24,36])
    a = np.exp(2j*np.pi/1000*orders*phase[:,None])
    v = a+.48*(rng.normal(size=a.shape)+1j*rng.normal(size=a.shape))
    t = Trace('audio',y,dict(db=20.,coherence=.72),np.ones(n),.9,
              phasors=hum.confirmation(y,v,orders),spectrum=hum.confirmation(y,v,orders))
    p = retrieve.plan(t)
    tab = retrieve.Table(p,np.arange(len(raw))*120,np.ones(len(raw)),raw,10000000,raw)
    return tab,np.full(len(raw),'de'),dict(correlation=.98,changes=.85,fit=.5,phase_weight=.45)


class CarrierTests(unittest.TestCase):
    def test_long_phase_has_two_spatial_checks_and_distinct_rivals(self):
        tab,g,s = observation(150)
        p = tab.plan
        p.trace.info['supported_harmonics'] = 5
        s['initial_gap'] = 1.
        score = np.zeros(len(g))
        score[0] = 100.
        send = lambda: carrier_match.wide_confirm(tab,g,0,s,score,score)
        a = send()
        self.assertGreater(a['wide_gap'],5.)
        self.assertEqual(a['wide_phase'],100.)
        tab.raw[12] = tab.raw[0]
        self.assertAlmostEqual(send()['wide_gap'],0.,5)
        # A nearby alternative describes the same interval.
        tab.starts[12] = tab.starts[0]+1
        self.assertGreater(send()['wide_gap'],5.)
        g[12] = 'gb'
        self.assertAlmostEqual(send()['wide_gap'],0.,5)
        p.trace.info['supported_harmonics'] = 1
        self.assertEqual(send(),{})

    def test_distant_models_must_agree(self):
        tab,g,s = observation(100)
        tab.plan.trace.info['supported_harmonics'] = 7
        s['initial_gap'] = 1.15
        a,b = np.zeros(len(g)),np.zeros(len(g))
        a[0],b[1] = 200.,160.
        with patch.object(carrier_match,'evidence',side_effect=[a,b]):
            r = carrier_match.wide_confirm(tab,g,0,s,a,a)
        self.assertLess(r['wide_gap'],0.)
        self.assertFalse(verdict.wide_supported(dict(grid='de',stats=r,plan=tab.plan)))
        for case in (2,3):
            with self.assertRaises(ValueError):
                carrier_match.predicted(181,case)

    def test_seconds_are_centered_between_phase_averages(self):
        # An autocorrelation impulse isolates the four integration taps.
        n = 51
        profile = np.zeros((2,2,2,241))
        profile[1,:,:,120] = 1.
        with patch.object(carrier_match.regional,'profiles',return_value=profile):
            op,_,_,_ = carrier_match.predicted.__wrapped__(n)
        expected = np.zeros_like(op)
        for j in range(n-5):
            expected[j+1:j+5,j] = np.array([.04,.46,.46,.04])/1.035
        np.testing.assert_allclose(op,expected,atol=1.e-12)

    def test_reference_wins_and_tie_fails(self):
        tab,g,s = observation()
        evidence = carrier_match.confirm(tab,g,0,s)
        self.assertGreater(evidence['carrier_gap'],4.)
        self.assertEqual(evidence['carrier_deficit'],0.)
        tab.raw[6] = tab.raw[0]
        self.assertAlmostEqual(carrier_match.confirm(tab,g,0,s)['carrier_gap'],0.,5)

    def test_limits_and_scope(self):
        tab,g,s = observation()
        g[0] = 'gb'
        self.assertEqual({},carrier_match.confirm(tab,g,0,s))
        g[0] = 'de'
        tab.plan.trace.spectrum = None
        self.assertEqual({},carrier_match.confirm(tab,g,0,s))
        for n in (44,121):
            with self.assertRaises(ValueError):
                carrier_match.predicted(n)
        with patch.object(carrier_match,'observe',return_value=None):
            self.assertEqual({},carrier_match.confirm(*observation()[:2],0,s))

    def test_both_noise_levels_must_agree(self):
        tab,g,s = observation()
        a,b = np.zeros(len(g)),np.zeros(len(g))
        a[0],b[1] = 100.,80.
        with patch.object(carrier_match,'evidence',side_effect=[a,b]):
            result = carrier_match.confirm(tab,g,0,s)
            self.assertLess(result['carrier_gap'],0.)
            self.assertGreater(result['carrier_deficit'],1.)
            self.assertFalse(verdict.carrier_supported(dict(grid='de',stats=result,plan=tab.plan)))

    def test_reject_untestable_and_weak_harmonics(self):
        tab,_,_ = observation()
        t = tab.plan.trace
        p,z,k,m,v = t.spectrum
        t.spectrum = (p,np.zeros_like(z),k,m,v)
        self.assertIsNone(carrier_match.observe(t))
        t.spectrum = (p,np.ones_like(z),k,m,v)
        self.assertIsNone(carrier_match.observe(t))


if __name__=='__main__':
    unittest.main()
