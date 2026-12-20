"""Distant Nordic reference support stays separate from the local model."""
import unittest
from unittest.mock import patch

import numpy as np
from scipy import ndimage as ndi

import halves
import interarea
import retrieve
import verdict
from traces import Trace


def sample(n, seed=52411):
    rng = np.random.default_rng(seed)
    t = np.arange(n*2)*.5+.25
    base = np.cumsum(rng.normal(size=(64,n*2))*.75,axis=1)
    base = ndi.gaussian_filter1d(base,1.3,axis=1)
    oscillation = np.sin(2*np.pi*.39*t+rng.uniform(-np.pi,np.pi,(len(base),1)))*2.
    measured = base+oscillation
    distant = base-.3*oscillation
    i,j = measured[:,::2],measured[:,1::2]
    raw = np.rint((i+j)*.5).astype('i2')
    detail = halves.encode(raw,i,j,np.ones_like(raw,dtype=bool))
    fine = np.interp(np.arange(n*10)*.1+.05,t,distant[0])
    x = ndi.gaussian_filter1d(fine,5.6)
    q = Trace('audio',x,dict(coherence=.92,db=24.),np.ones(n),1.,sigma=.56,phasors=())
    p = retrieve.plan(q)
    refs = ndi.gaussian_filter1d(raw.astype(float),p.sigma,axis=1)[:,1:-1]
    return retrieve.Table(p,np.arange(len(base))*80.,np.linspace(-.001,-1.,len(base)),
                          refs,9000000,raw,detail)


class InterareaTests(unittest.TestCase):
    def test_aligned_null_and_timing_trials(self):
        tab = sample(30)
        q = tab.plan.trace
        # A difficult boundary is present for some offsets but completely
        # absent from the optimal fit. It cannot count toward support.
        q.y[:] = 0.
        q.y[10:20] = 100.
        raw = np.zeros_like(tab.raw[:1])
        code = halves.encode(raw,raw,raw,np.ones_like(raw,dtype=bool))
        _,_,_,_,scale = interarea.factors(30,q.sigma,.05)
        stable,fixed,shift,error = interarea.score(q,raw,code)
        self.assertAlmostEqual(error[0],0.)
        self.assertAlmostEqual(fixed[0],scale-np.log(len(interarea.ALIGN)))
        self.assertAlmostEqual(stable[0],fixed[0])
        with patch.object(interarea,'ALIGN',np.array([0])):
            one = interarea.score(q,raw,code)
        self.assertAlmostEqual(one[0][0],scale)

    def test_incomplete_winner_is_disqualified(self):
        tab = sample(45)
        winner = interarea.compare(tab,tab.count)
        self.assertIsNotNone(winner)
        self.assertEqual(winner['start'],tab.starts[0])
        self.assertEqual(winner['stats']['alignment_step_s'],.5)
        tab.detail[0,5] = 0
        self.assertIsNone(interarea.compare(tab,tab.count))
        tab.detail = None
        self.assertIsNone(interarea.compare(tab,tab.count))

    def test_score_is_penalized_for_full_search_and_rejects_tie(self):
        tab = sample(60)
        before = interarea.compare(tab,tab.count)
        after = interarea.compare(tab,tab.count*100)
        self.assertAlmostEqual(before['stats']['area_support']-after['stats']['area_support'],np.log(100))
        self.assertEqual(before['stats']['separation'],after['stats']['separation'])
        tab.detail[8],tab.raw[8],tab.refs[8] = tab.detail[0],tab.raw[0],tab.refs[0]
        self.assertIn(verdict.OTHER,verdict.checks(interarea.compare(tab,tab.count))[0])

    def test_unqualified_lengths_and_high_rate(self):
        for n in (24,29,30,60,61):
            plan=sample(n).plan
            self.assertEqual(interarea.eligible(plan),30<=n<=60)
            plan.rate=5
            self.assertFalse(interarea.eligible(plan))
        for n in (29,61):
            with self.assertRaises(ValueError):
                interarea.factors(n,.5,.1)


if __name__=='__main__':
    unittest.main()
