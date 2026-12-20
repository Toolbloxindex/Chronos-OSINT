"""Numerical parity, clock reconstruction and weak scene checks."""
from pathlib import Path
import unittest

import numpy as np
from scipy import ndimage as ndi
import clockfit
import light
import motion
import retrieve
import verdict


class MotionTest(unittest.TestCase):
    def test_cpu_and_training_runtime(self):
        with np.load(Path(__file__).with_name('motion_check.npz'), allow_pickle=False) as data:
            z = data['z'].T.copy()
            x = motion.mobile_features(z)
            np.testing.assert_allclose(x, data['x'].T, atol=1e-6)
            np.testing.assert_allclose(motion.infer(x), data['out'].T, atol=1e-5)
        f, sd = motion.ensemble(z)
        neg, other = motion.ensemble(z.conj())
        np.testing.assert_allclose(f, -neg, atol=2.e-5)
        np.testing.assert_allclose(sd, other, atol=2.e-5)
        self.assertGreater(float(sd.min()), 0.)

    def test_clock_rounding(self):
        fps = 30.
        t = np.arange(60*30)/fps
        true = t*(1.+.001)+.003*np.sin(.22*t)
        pts = (true*600).round()/600.
        old, hz, residual = light.clock(pts)
        coarse, fine = clockfit.fit(pts, hz, residual)
        def error(x):
            return np.std(ndi.gaussian_filter1d((x-true)*50000, 1.6*fps, order=1)*fps)
        self.assertLess(error(fine),error(old))
        self.assertLess(np.max(abs(fine-pts)),.002)
        self.assertTrue(np.all(np.diff(fine)>0))
        self.assertIsNone(clockfit.fit(pts,hz,.0005))
        self.assertIsNone(clockfit.fit(t+np.sin(t)*.003,hz,.004))

    def test_dark_scene(self):
        n = 55*30
        t = np.arange(n)/30
        self.assertIsNone(motion.estimate(np.zeros((n,64,32),'u2'), t, t, 30, 0,
                                         np.arange(n//3)/10, {'alias_hz':10.}))

    def test_direction(self):
        z = np.exp(2j*np.pi*np.arange(16)/16)[None,:,None]*np.ones((600,1,8))
        k = motion.pitch(z)
        self.assertAlmostEqual(k, 1., delta=.02)
        self.assertEqual(motion.scan_support(z, k), 1.)
        self.assertEqual(motion.scan_support(z, -k), 0.)
        z[200:] = z[200:].conj()
        self.assertLess(motion.scan_support(z,k), .5)
        self.assertGreater(motion.scan_support(z,k), .2)
        self.assertEqual(motion.scan_support(np.ones_like(z), 0.), 0.)

    def test_rolling_lamp_phase(self):
        # A non-stationary exposure and a strongly shifting scene.
        import walking
        t = np.arange(90.)
        y = 16*np.sin(t*.21)+8*np.cos(t*.55)
        a, pts, _ = walking.render(y, np.random.default_rng(763208), 60000/1001)
        track = light.estimate(a,pts)
        self.assertEqual(track.seconds,90)
        self.assertTrue(track.info.get('moving'))
        self.assertTrue(track.info['clock_refined'])
        self.assertIn('exposure_fit',track.info)
        p = retrieve.plan(track)
        self.assertEqual(len(p.values),84)
        self.assertGreater(np.corrcoef(ndi.gaussian_filter1d(y,1.6)[3:-3],p.values)[0,1],.92)
        path, sd = track.phase_path
        self.assertEqual(len(path), track.seconds*10)
        self.assertGreater(float(sd.min()), 0.)
        self.assertGreater(np.corrcoef(path[35:-30:10],p.values)[0,1],.9)
        self.assertIsNone(retrieve.sparse_plan(track))

        # A compelling neural fit cannot overrule inconsistent local phase.
        s = dict(distinct=20, separation=2., tail_gap=3., bias=0., variation=5.,
                 correlation=.99, changes=.93, fit=1.5, halves=(.99,.99),
                 fluctuations=.79, fluctuation_error=1.,
                 lag_correlation=.99, lag_changes=.92, lag_fit=2., lag_penalty=0.)
        match = dict(plan=p, stats=s, count=1000000, grid='gb')
        self.assertFalse(verdict.checks(match)[0])
        pitch = track.info['spatial_bin']
        track.info['spatial_bin'] = 0.
        self.assertIn(verdict.WEAK,verdict.checks(match)[0])
        track.info['spatial_bin'] = pitch
        for key, bad in [('changes',.87),('fit',2.86),('fluctuations',.58),
                         ('fluctuation_error',1.8),('lag_correlation',.81),('lag_changes',.76),
                         ('lag_fit',5.8),('lag_penalty',.8)]:
            with self.subTest(key=key):
                result = verdict.checks(dict(match,stats={**s, key:bad}))
                self.assertIn(verdict.FIT if key in ('changes','fit') else verdict.MULTISCALE,
                              result[0])
        track.info['phase_lock'] = .18
        self.assertIn(verdict.MULTISCALE,verdict.checks(match)[0])


if __name__ == '__main__':
    unittest.main()
