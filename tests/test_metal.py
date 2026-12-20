"""The optional accelerator must preserve phase, gaps and absolute distances."""
import os
from threading import Event
import unittest
from unittest.mock import patch

import numpy as np

import accelerator
import capture
import instrument
import retrieve
from traces import Trace


def case(w, seed, shift=True, guard=None, n=None, bias=48):
    rng = np.random.default_rng(seed)
    trace = Trace('audio', rng.normal(size=10*max(8,w+4)), {}, np.ones(w+4), .99,
                  phasors={}, start=17)
    q = rng.normal(.12, 5, w).cumsum()*.2 + bias
    early, late = (q+rng.normal(sign*.1, .6, w) for sign in (-1, 1))
    sg = .67 if shift else 1.6
    p = retrieve.Plan(trace,q,1,sg,2,2.4,.01,
                      guard or max(3,len(retrieve.fir(sg))//2),
                      seed%7+1,(early,late) if shift else ())
    raw = rng.integers(bias-40, bias+41, size=n or 3983+w, dtype='i2')
    raw[17] = -32768
    raw[len(raw)//2:len(raw)//2+2] = 32767
    return p, raw


def direct(p, ref):
    q = p.values
    if p.variants:
        a,b = p.variants
        y,d = .65*q+.175*(a+b), (b-a)*.5
        diff = ref.astype('d')-y
        def bilinear(x,z):
            return ((np.diff(x,axis=-1)*np.diff(z,axis=-1)).sum(-1)
                    + p.alpha*((x*z).sum(-1)+(p.anchor-1)*x.mean(-1)*z.sum(-1)))
        h = np.clip(bilinear(diff,d)/bilinear(d,d),-1,1)
        q = y+h[:,None]*d
    u = ref-q
    return -(p.alpha*(u.var(1)+p.anchor*u.mean(1)**2)
             + np.square(np.diff(u,axis=1)).sum(1)/u.shape[1])


class FallbackTest(unittest.TestCase):
    def test_cpu_switch_and_mask(self):
        p, raw = case(19, 4114, n=101301)
        with patch.dict(os.environ, CHRONOS_CPU='1'):
            self.assertFalse(accelerator.available())
            self.assertIsNone(accelerator.search(raw,p,retrieve.fir(p.sigma),28))
            want = retrieve.lookup_block((4,raw,0,1), {'a': p})['a']
        with patch.object(accelerator,'available',return_value=True), \
             patch.object(accelerator,'search',return_value=None) as backend:
            got = retrieve.lookup_block((4,raw,0,1), {'a': p})['a']
            self.assertEqual(backend.call_count,1)
        self.assertEqual(got.count, want.count)
        np.testing.assert_array_equal(got.starts,want.starts)
        np.testing.assert_array_equal(got.refs,want.refs)

    def test_cancellation_clears_tiles(self):
        signal = Event()
        signal.set()
        p,raw = case(16, 1112)
        with patch.object(accelerator,'clear') as clear:
            with self.assertRaises(capture.Cancelled):
                instrument.compare({'audio':p.trace}, {}, cancel=signal)
            self.assertEqual(clear.call_count,1)
        with self.assertRaises(capture.Cancelled):
            retrieve.lookup_block((4,raw,0,1),{'a':p},signal)

    def test_projection(self):
        p,_ = case(31,157)
        q,c,m = accelerator.projections(p)
        d = (p.variants[1]-p.variants[0])*.5
        self.assertAlmostEqual(m,float(d.mean()))
        self.assertAlmostEqual(q[:,1].sum(),0)
        self.assertAlmostEqual(c,p.alpha*(d.var()+p.anchor*m*m)+np.sum(np.diff(d)**2)/len(d))


@unittest.skipUnless(accelerator.available(),'Local Apple GPU unavailable or disabled')
class AppleSearchTest(unittest.TestCase):
    def tearDown(self):
        accelerator.clear()

    def compare(self,p,raw,overlap=0,k=31,check_positions=True):
        t = 1518176448
        gpu = retrieve.search_accelerated(t,raw,overlap,p,k)
        self.assertIsNotNone(gpu)
        r,b = retrieve.prepare_band(raw,1,p)
        cpu = retrieve.search_prepared(t,r,b,overlap,p,k=k,raw=raw)
        self.assertEqual(cpu.count,gpu.count)
        self.assertEqual(len(cpu.starts),len(gpu.starts))
        if not gpu.count:
            return
        if check_positions:
            np.testing.assert_array_equal(np.sort(cpu.starts),np.sort(gpu.starts))
        starts = (gpu.starts+p.delay-t).astype(int)
        ref = np.lib.stride_tricks.sliding_window_view(r,len(p.values))[starts]
        np.testing.assert_allclose(ref,gpu.refs,atol=6.e-5,rtol=4.e-7)
        np.testing.assert_allclose(direct(p,gpu.refs),gpu.scores,atol=2.e-5,rtol=1.e-6)
        np.testing.assert_allclose(np.sort(cpu.scores),np.sort(gpu.scores),atol=.002,rtol=4.e-5)
        np.testing.assert_array_equal(gpu.raw,np.lib.stride_tricks.sliding_window_view(
            raw,p.trace.seconds)[starts-p.trim])
        for i in starts:
            self.assertFalse((np.abs(raw[i-p.guard:i+len(p.values)+p.guard].astype(int))>500).any())

    def test_edges_and_shifts(self):
        for i,w in enumerate((3,7,18,33,45,57,63,64,64,65,68,71,109,265,580,900)):
            with self.subTest(width=w, shift=i<8):
                p,r = case(w,473+i,i<8,bias=(-91,17,344,0)[i%4])
                self.compare(p,r,overlap=12+19*i)

    def test_guard_and_empty(self):
        p,r = case(13,52,guard=13)
        self.compare(p,r)
        for g in (0,-1):
            t = r[50:50+len(p.values)+2*p.guard].copy()
            self.compare(p,t)
            t[g] = 9999
            self.compare(p,t)
        self.compare(p,np.zeros_like(r))
        self.compare(p,np.full_like(r,-32768))

    def test_short_final_tile(self):
        p,r=case(113,477,False,guard=11)
        for extra in (0,1,2,4,8,15,32,63,64,65):
            self.compare(p,r[48:48+len(p.values)+2*p.guard+extra])

    def test_repeated_tiny_steps(self):
        for i,w in enumerate((9,61,64,83,194)):
            p,r=case(w,757+i,shift=False,bias=312)
            r[:]=312
            r[::6]=313
            r[::13]=311
            r[::181]=314
            self.compare(p,r,check_positions=False)


if __name__=='__main__':
    unittest.main()
