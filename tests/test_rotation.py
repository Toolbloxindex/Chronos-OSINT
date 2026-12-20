"""Independent candidate heaps and the direct moving-light check."""
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np
from scipy import ndimage as ndi

import instrument
import motion_match as mm
import retrieve
from traces import Trace
import verdict


def example(n=110):
    rng = np.random.default_rng(37489251)
    raw = np.cumsum(rng.integers(-4,5,size=(52,n),dtype='i2'),axis=1).astype('i2')
    slow = ndi.gaussian_filter1d(raw.astype(float),1.6,axis=1,mode='nearest')
    y = np.interp(np.arange(n*10)*.1,np.arange(n)+.5,slow[0])
    path = (y.copy(),np.ones(len(y)))
    # Matching complex 100 Hz phasors at integer second centres.
    phi = (np.cumsum(raw[0])-.5*raw[0])*4.e-3*np.pi
    z = np.exp(1j*phi.repeat(10)[:,None,None])*np.exp(
            2j*np.pi*.35*(np.arange(16)[None,:,None]+.5)/16)*np.ones((1,1,8))
    rotations = (y.copy(),mm.directions(z)*2)
    info = dict(moving=True, scan_support=.92, phase_lock=.6, spatial_bin=.35,db=22.,
                method='Simulated lamp',coherence=.88,uncertainty_mhz=4.)
    q = Trace('video',y,info,np.ones(n),.9,phase_path=path,rotations=rotations)
    p = retrieve.plan(q)
    starts = np.arange(len(raw))*240.
    # Only the second search has the matching candidate.
    def table(ix):
        return retrieve.Table(p,starts[ix],-np.ones(len(starts[ix])),slow[ix,3:-3],2700000,raw[ix])
    col = table(slice(1,None))
    col.extra = table(slice(None))
    return col


class RotationTests(unittest.TestCase):
    def test_long_ramp_still_needs_consistent_phase_changes(self):
        # A smooth fit to the wrong region may look persuasive for minutes.
        p = example(150).plan
        s = dict(distinct=40, separation=.67, tail_gap=1.25, bias=.11,
                 variation=22.7, correlation=.988, changes=.86, fit=3.59,
                 halves=(.995,.981), fluctuations=.66, fluctuation_error=.94,
                 lag_correlation=.974, lag_changes=.79, lag_fit=4.07, lag_penalty=0.)
        m = dict(plan=p, stats=s, count=1000000, grid='nordic')
        self.assertIn(verdict.MULTISCALE, verdict.checks(m)[0])
        s['lag_changes'] = .90
        self.assertFalse(verdict.checks(m)[0])

    def test_candidate_union_and_day_removal(self):
        col = example()
        m = mm.compare({'nordic':col})
        self.assertEqual(m['start'],0.)
        self.assertEqual(m['count'],col.count)
        self.assertGreater(m['stats']['rotation_gap'],0.)
        self.assertFalse(verdict.checks(m)[0])
        outcome = verdict.evaluate({'nordic':{'video':col}})
        self.assertTrue(outcome['accepted'])
        self.assertEqual(outcome['best']['start'],0.)
        self.assertIn('rotation_gap',outcome['best']['stats'])
        report = instrument.compact(outcome['best'],0,True)
        self.assertEqual(report['eligible_starts'],col.count)
        self.assertFalse(report['corroborated'])
        self.assertEqual(len(report['plot']['measured']),len(report['plot']['reference']))
        masked = col.filter(lambda starts: starts>0)
        self.assertGreater(mm.compare({'nordic':masked})['start'],0.)
        self.assertFalse(verdict.evaluate({'nordic':{'video':masked}})['accepted'])
        with self.assertRaises(ValueError):
            col.filter(col.starts>0)

    def test_tied_grid_and_missing_measures(self):
        col = example()
        m = mm.compare({'de':col,'gb':col})
        self.assertEqual(m['stats']['separation'],0.)
        self.assertIn(verdict.OTHER,verdict.checks(m)[0])
        col.extra.count += 2
        self.assertIsNone(mm.compare({'de':col}))
        self.assertIsNone(mm.compare({'gb':replace(col,extra=None)}))

    def test_hypotheses_in_conflict(self):
        col = example()
        m = mm.compare({'de':col})
        # The alternate fit can never override an accepted competing time.
        with patch.object(verdict,'combined',return_value=dict(m,start=480.)):
            outcome = verdict.evaluate({'de':{'video':col}})
        self.assertFalse(outcome['accepted'])
        self.assertIn(verdict.MOTION_CONFLICT,outcome['reasons'])

    def test_demand_transfer_across_time(self):
        col = example()
        m = mm.compare({'de':col})
        for key,bad in [('lowest_correlation',.8),('robust_gap',-.4),('rotation_gap',-.3),
                        ('max_bias',11.),('slope_halves',[.85,.56])]:
            with self.subTest(key=key):
                row = dict(m,stats={**m['stats'],key:bad})
                self.assertTrue(verdict.checks(row)[0])

    def test_smooth_ramp_cannot_override_phase(self):
        m = mm.compare({'gb':example()})
        m['stats'].update(rotation_gap=-.03,fit=1.6)
        self.assertIn(verdict.MULTISCALE, verdict.checks(m)[0])
        m['stats'].update(level_support=.6)
        self.assertIn(verdict.MULTISCALE, verdict.checks(m)[0])
        m['stats'].update(level_support=.95)
        self.assertFalse(verdict.checks(m)[0])
        m['stats'].update(fit=4.)
        self.assertIn(verdict.MULTISCALE, verdict.checks(m)[0])

    def test_same_valid_starts_and_gap_guard(self):
        col = example()
        q = col.plan.trace
        rng = np.random.default_rng(5873)
        data = rng.integers(-35,36,4900,dtype='i2')
        data[1600:1710] = col.extra.raw[0]
        data[1900:2010] = col.extra.raw[0]
        data[1901] = 32767
        class Segment:
            start = 0
            end = len(data)
            grid = 'gb'
            def load(self):
                return data
        with patch.object(retrieve, 'blocks',return_value=[Segment()]):
            t = retrieve.search_grid({'video':q},'gb',workers=1)['video']
        self.assertEqual(t.count,t.extra.count)
        self.assertGreater(t.count,1000)
        for t0 in (t,t.extra):
            self.assertFalse(np.any((t0.starts<=1901)&(t0.starts+q.seconds>1901)))
            self.assertTrue((abs(t0.raw)<500).all())
        m = mm.compare({'gb':t})
        self.assertAlmostEqual(m['start'],1600,delta=1)
