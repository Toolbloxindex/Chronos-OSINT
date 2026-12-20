"""Short light measurements away from nominal and ambiguous slow ramps."""
import unittest
import numpy as np

import camera
import light
import retrieve
from traces import Trace
import verdict


class DisplacedLightTest(unittest.TestCase):
    def test_absolute_lamp_uses_measured_detail_only(self):
        y = 12*np.sin(np.arange(20)*.69)
        a, t, _ = camera.camera(y, np.random.default_rng(591282), 50,
                                'steady', carrier=120)
        q = light.estimate(a, t, 60)
        ordinary = retrieve.plan(q)
        self.assertEqual(ordinary.rate, 1)
        self.assertEqual(ordinary.sigma, 1.6)
        self.assertIsNotNone(q.rapid)
        detail = retrieve.plan(q, high_rate=True)
        self.assertEqual(detail.rate, 5)
        self.assertEqual(detail.delay, 1.)
        np.testing.assert_array_equal(detail.values, q.rapid[10:-10:2])
        self.assertEqual(len(detail.values), 5*(q.seconds-2))
        q.rapid = None
        self.assertEqual(retrieve.plan(q, high_rate=True).rate, 1)

    def test_high_rate_ramp_needs_absolute_fit(self):
        x = 14*np.sin(np.arange(450)*.027)
        q = Trace('video', x, dict(db=28., coherence=.97), np.ones(45), .9, rapid=x)
        s = dict(separation=2., tail_gap=3., distinct=40, fit=1.35,
                 correlation=.992, changes=.97, halves=[.99, .98],
                 bias=-2.7, variation=7.)
        m = dict(plan=retrieve.plan(q, True), stats=s, count=380_000)
        self.assertIn(verdict.FIT, verdict.checks(m)[0])
        s['fit'] = .31
        self.assertFalse(verdict.checks(m)[0])

    def test_relative_light_rejects_offset_despite_correlation(self):
        x = 14*np.sin(np.arange(120)*.024)
        q = Trace('video', x, dict(amplitude=1., spatial_fraction=.99,
                  coherence=.95), np.ones(12), .96, relative=True, sigma=.165)
        s = dict(separation=1., tail_gap=1.6, distinct=40, fit=.30, top=.99,
                 correlation=.9996, changes=.85, gain=.99, halves=[.99, .98],
                 bias=-5.3, variation=10.)
        m = dict(plan=retrieve.plan(q, True), stats=s, count=380_000)
        self.assertIn(verdict.FIT, verdict.checks(m)[0])
        s['bias'] = -.9
        self.assertFalse(verdict.checks(m)[0])

    def test_faint_hum_needs_stronger_separation(self):
        x = 14*np.sin(np.arange(600)*.014)
        q = Trace('audio', x, dict(line_hz=120, db=3., harmonic=2,
                  coherence=.06, supported_harmonics=3), np.ones(60), .6)
        s = dict(separation=1.4, tail_gap=2., distinct=40, fit=2.2,
                 correlation=.99, changes=.96, halves=[.99, .98],
                 bias=.1, variation=14.)
        m = dict(plan=retrieve.plan(q, True), stats=s, count=380_000, grid='kr')
        self.assertIn(verdict.OTHER, verdict.checks(m)[0])
        s.update(separation=2., tail_gap=3.)
        self.assertFalse(verdict.checks(m)[0])

    def test_strong_excursion(self):
        for direction in (-1, 1):
            for fps in (30, 60):
                with self.subTest(direction=direction, fps=fps):
                    y = direction*(129.+10.*np.sin(np.arange(24)*.25))
                    a, t, _ = camera.camera(y, np.random.default_rng(745315+fps), fps,
                                            'drift', axis=int(fps==30))
                    obs = light.estimate(a, t)
                    self.assertIsNotNone(obs.optical)
                    self.assertLess(abs(float(obs.y.mean()-y.mean())), 4.)
                    self.assertLess(float((obs.y[15:-10:10]-y[1:-1]).std()), .8)
                    self.assertGreater(obs.info['db'], 16.)

    def test_slow_ramp_alone_is_insufficient(self):
        q = Trace('video', np.linspace(145., 119., 240), dict(db=11., coherence=.99),
                  np.ones(24), .85)
        s = dict(separation=2., tail_gap=3., distinct=40, fit=.27,
                 correlation=.999, changes=.97, halves=[.99, .85],
                 bias=-.09, variation=7.)
        m = dict(plan=retrieve.plan(q), stats=s, count=380_000_000)
        reasons, _, _ = verdict.checks(m)
        self.assertIn(verdict.SHORT, reasons)

    def test_unrelated_light(self):
        # A regular strobe far from the grid band is not a clock.
        y = 13*np.sin(np.arange(24)*.24)
        a, t, _ = camera.camera(y, np.random.default_rng(8617), 30, 'drift',
                                carrier=101.41)
        try:
            q = light.estimate(a, t)
        except light.WeakSignal:
            return
        self.assertTrue(q.optical is None or q.quality < .30 or
                        abs(q.y.mean()) > 300)
