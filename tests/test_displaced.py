"""Short light measurements away from nominal and ambiguous slow ramps."""
import unittest
import numpy as np

import camera
import light
import retrieve
from traces import Trace
import verdict


class DisplacedLightTest(unittest.TestCase):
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
