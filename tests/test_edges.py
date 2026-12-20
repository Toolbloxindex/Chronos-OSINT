"""Short-clip carrier fade and media start accounting."""
import unittest
from unittest.mock import patch

import numpy as np

from capture import FS
import hum
import retrieve
from traces import Trace, WeakSignal


def fading(n=70, left=12, right=0):
    t = np.arange(n*10)*.1
    k = np.arange(2,14,2)*2*np.pi/1000
    a = np.broadcast_to(np.exp(1j*k*33.),(n,len(k))).copy()
    p = np.ones(n)*.8
    for part in (slice(0,left),slice(n-right,n)):
        a[part] *= .05
        p[part] *= .03
    return Trace('audio',10*np.cos(t*.32),{},p,.73,
                 spectrum=(np.zeros(n),a,k,np.ones(len(k)),np.zeros(len(k))))


class LossAtEdge(unittest.TestCase):
    def test_only_coincident_loss(self):
        for a,b in [(11,0),(0,10),(7,8)]:
            q = fading(left=a,right=b)
            i,j = hum.stable_span(q)
            self.assertAlmostEqual(i,a,delta=2)
            self.assertAlmostEqual(j,70-b,delta=2)
            q.profile[:] = .72
            self.assertEqual(hum.stable_span(q),(0,70))
        q = fading(left=0)
        q.profile[:10] = .02
        self.assertEqual(hum.stable_span(q),(0,70))

    def test_insufficient_evidence(self):
        for q in [fading(42),fading(50,15),fading(70,24),fading(80,0,2)]:
            self.assertEqual(hum.stable_span(q),(0,q.seconds))
        q = fading()
        q.sigma = .55
        self.assertEqual(hum.stable_span(q),(0,70))
        q.sigma = 1.6
        q.spectrum[1][:] = 0.
        self.assertEqual(hum.stable_span(q),(0,70))

    def test_quieter_edge_retains_several_coherent_tones(self):
        for left,right in [(14,0),(0,14)]:
            q = fading(left=left,right=right)
            part = slice(0,14) if left else slice(-14,None)
            q.spectrum[1][part,:2] = .42
            self.assertEqual(hum.stable_span(q),(0,70))

    def test_original_start_and_one_remeasurement(self):
        original = fading()
        a,b = hum.stable_span(original)
        self.assertGreater(a,9)
        x = np.arange(70*FS,dtype='f')
        with patch.object(hum,'measure_hum',side_effect=[original,fading(b-a,0)]) as fn:
            q = hum.estimate(x)
            self.assertEqual(fn.call_count,2)
            np.testing.assert_array_equal(fn.call_args[0][0],x[a*FS:b*FS])
            self.assertTrue(q.info['hum_fade'])
            self.assertEqual(q.start,a)
            plan = retrieve.plan(q)
            self.assertEqual(plan.delay,a+plan.trim)
            self.assertEqual(q.seconds,b-a)

    def test_skip_reselection_and_fallback(self):
        x = np.zeros(70*FS)
        q = fading()
        with patch.object(hum,'measure_hum',return_value=q) as fn:
            self.assertIs(hum.estimate(x,hz=60),q)
            self.assertIs(hum.estimate(x,select=False),q)
            self.assertEqual(fn.call_count,2)
        with patch.object(hum,'measure_hum',side_effect=[q,WeakSignal('low')]):
            self.assertIs(hum.estimate(x),q)
