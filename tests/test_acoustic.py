"""CPU parity and invariants of the short microphone refinement."""
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from scipy import ndimage as ndi

import acoustic
from audio_features import acoustic_features
from capture import FS
import hum


class TestAcoustic(unittest.TestCase):
    def test_cpu_matches_training_runtime(self):
        path = Path(__file__).with_name('acoustic_check.npz')
        with np.load(path, allow_pickle=False) as data:
            y = acoustic.infer(data['lines'], data['aux'])
            np.testing.assert_allclose(y, data['result'], rtol=2.e-5, atol=1.e-5)

    def test_arbitrary_static_gain_and_phase(self):
        rng = np.random.default_rng(55191)
        h = np.arange(1, 75)
        z = rng.normal(size=(380, len(h))) + 1j*rng.normal(size=(380, len(h)))
        s = abs(rng.normal(size=z.shape))
        factor = np.exp(rng.normal(size=len(h)) + 1j*rng.normal(size=len(h)))
        reference = 18 * np.sin(.017*np.arange(len(z)))
        phase = .1 * (np.cumsum(reference) - .5*reference)
        z[:, :8] += 4.*np.exp(2j*np.pi/1000 * phase[:, None] * h[:8])
        before = acoustic_features(z, s, h, reference)
        after = acoustic_features(z*factor, s*abs(factor)**2, h, reference)
        for a,b in zip(before, after):
            np.testing.assert_allclose(a,b,rtol=2.e-5,atol=2.e-5)
        adjusted, _ = acoustic.denoise(z,s,h,reference)
        self.assertAlmostEqual(float(adjusted.mean()), float(reference.mean()), places=8)

    def test_flat_input_gets_no_correction(self):
        self.assertIsNone(acoustic.denoise(None, None, None, np.ones(420)))

    def test_refinement_cannot_rewrite_carrier_evidence(self):
        rng = np.random.default_rng(707402)
        n = 36
        t = np.arange(n*FS)/FS
        f = ndi.gaussian_filter1d(rng.standard_normal(10*n), 24) * 55.
        y = np.interp(t*10, np.arange(len(f)), f)
        phase = 2*np.pi*(t*50. + np.cumsum(y)/(1000*FS))
        audio = (.25*np.sin(2*phase) + .13*np.sin(6*phase) +
                 .14*np.sin(24*phase) + .78*rng.standard_normal(len(t))).astype('f')
        with patch.object(acoustic, 'denoise', return_value=None):
            physical = hum.estimate(audio)
        refined = hum.estimate(audio)
        self.assertIn('acoustic_correction_mhz', refined.info)
        self.assertAlmostEqual(float(physical.y.mean()), float(refined.y.mean()), places=6)
        for key in ('phasors', 'spectrum'):
            for a,b in zip(getattr(physical,key),getattr(refined,key)):
                np.testing.assert_array_equal(a,b)


if __name__ == '__main__':
    unittest.main()
