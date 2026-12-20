"""Spatial filtering is selected using the video alone."""
import unittest
from unittest.mock import patch

import numpy as np
from scipy import ndimage as ndi

import isolate
import light
from traces import Trace, corr


def recording(seconds=45):
    rng = np.random.default_rng(128452)
    t = np.arange(30*seconds)/30.04
    y = 8.*np.sin(.41*t)+5.*np.cos(.19*t)
    theta = 2*np.pi*(100.*t+2*np.cumsum(y)/30040.)
    frame = rng.uniform(45.,160.,size=(1,64,32))
    band = np.cos(theta[:,None,None]+2*np.pi*1.7*np.arange(64)[None,:,None]/64)
    x = frame*(1.+.008*band)+rng.normal(size=(len(t),64,32))*.18
    m = np.clip(x*256.,0,65535).astype('uint16')
    z = np.arange(seconds*10)*.1
    v = 8.*np.sin(.41*z)+5.*np.cos(.19*z)
    info = dict(fps=30.04,cadence_hz=30.04,clock_error_ms=1.3,alias_hz=9.88,phase_noise=4.)
    q = Trace('video',v,info,np.ones(seconds),.65)
    return m,t,q


class SpatialTest(unittest.TestCase):
    def test_chunk_edge(self):
        m,_,_ = recording(18)
        out = isolate.curvature(m)
        x = np.log(np.maximum(m.astype('f')/256.,8.))
        x = -.5*np.diff(np.pad(x,((1,1),(0,0),(0,0)),mode='reflect'),n=2,axis=0)
        z = x/np.sqrt(ndi.uniform_filter1d(x*x,11,axis=0).clip(2.e-8))
        ref = z.reshape(len(x),32,2,16,2).mean((2,4)).reshape(len(x),-1)
        np.testing.assert_allclose(out,ref,atol=2.e-6)

    def test_timing_and_both_halves(self):
        m,t,q = recording()
        phase,score,diag = isolate.recover(m,t,q)
        self.assertGreater(diag['test_contrast_db'],13.)
        self.assertEqual(len(score),45)
        self.assertGreater(corr(light.velocity(phase,1.6)[35:-35],q.y[35:-35]),.98)
        m[650:] = m[650].copy()
        self.assertIsNone(isolate.recover(m,t,q))

    def test_no_carrier(self):
        z = np.zeros((300,512),dtype='F')
        self.assertIsNone(isolate.resolve(z))
        rng = np.random.default_rng(113)
        noise = rng.normal(size=z.shape)+1j*rng.normal(size=z.shape)
        self.assertIsNone(isolate.resolve(noise))

    def test_selection_and_failure(self):
        m,t,original = recording(20)
        with patch.object(light,'initial_measurement',return_value=original):
            q = light.estimate(m,t)
            self.assertEqual(q.info['method'],'Spatially filtered light')
            self.assertEqual(q.sigma,.525)
            self.assertIs(light.estimate(m,t,60),original)
            with patch.object(isolate,'recover',side_effect=np.linalg.LinAlgError):
                self.assertIs(light.estimate(m,t),original)
        original.relative = True
        self.assertIsNone(isolate.recover(m,t,original))
        original.relative = False
        self.assertIsNone(isolate.recover(m,np.r_[t[:301],t[301:]+.55],original))

    def test_good_original_unchanged(self):
        m,t,q = recording(20)
        q.info['moving'] = True
        self.assertIsNone(isolate.recover(m,t,q))
        del q.info['moving']
        q.info['phase_noise'] = .08
        self.assertIsNone(isolate.recover(m,t,q))
