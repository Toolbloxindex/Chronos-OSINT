"""Calibration of the controlled noise comparison."""
import unittest

import numpy as np

from crowd import mixture


class CrowdCalibration(unittest.TestCase):
    def test_recordings_are_normalized_separately(self):
        # The two tones have very different initial amplitudes and no
        # shared FFT bins. The final RMS ratio must match the label.
        phase = np.arange(8000)*2*np.pi/8000
        x = 1.e-3*np.sin(phase*100)+.04
        y = np.column_stack((.8*np.sin(phase*214),.4*np.sin(phase*214)))
        for db in (-6,0,6):
            output = mixture(x,y,db)
            spectrum = abs(np.fft.rfft(output))
            self.assertAlmostEqual(20*np.log10(spectrum[214]/spectrum[100]),db,places=4)
            self.assertAlmostEqual(float(np.max(abs(output))),.8,places=5)
        plain = mixture(x,y,None)
        self.assertAlmostEqual(float(np.fft.rfft(plain)[214].real),0.,delta=.01)

    def test_input_preserved_and_silence_rejected(self):
        y = np.random.default_rng(9456).normal(size=(8000,2)).astype('f')
        copied = y.copy()
        mixture(y[:,0],y,6)
        np.testing.assert_array_equal(y,copied)
        with self.assertRaises(ValueError):
            mixture(y[:-1],y,0.)
        with self.assertRaises(ValueError):
            mixture(y,np.zeros_like(y),0.)
