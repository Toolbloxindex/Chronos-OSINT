import unittest
from datetime import datetime
import numpy as np
from features import FS, estimates, mic, optical
from match import search, windows, unit
from checks import assess, decide


class Tests(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(42)
        self.r=self.rng.normal(size=3000)*20
        self.clock=datetime(2017,1,1)

    def test_exact_and_masked(self):
        r=self.r
        q=r[800:920].copy()
        bad=np.zeros(len(r),bool)
        out=search({'q':q},[(self.clock,r,bad)],skip=0)['q']
        self.assertEqual(out[1],2881)
        self.assertEqual((out[0][0][1]-self.clock).total_seconds(),800)
        self.assertAlmostEqual(out[0][0][0],1.)
        bad[851]=True
        masked=search({'q':q},[(self.clock,r,bad)])['q']
        self.assertEqual(masked[1],2881-120)
        self.assertLess(masked[0][0][0],.9)

    def test_flat_reference(self):
        w=windows(np.ones(1000)*5,np.zeros(1000,bool),100)
        self.assertTrue((w==0).all())
        with self.assertRaises(ValueError):
            unit(np.zeros(50))

    def test_empty_or_short(self):
        self.assertEqual(assess([],[],{},'video')['verdict'],'insufficient')
        self.assertEqual(decide({}, {})['verdict'],'insufficient')
        r=self.r
        q=r[:44]
        out=search({'q':q},[(self.clock,r,np.zeros(len(r),bool))])['q']
        self.assertEqual(assess(q,out[0],{},'video')['verdict'],'insufficient')

    def test_disagree(self):
        d={'auto':{'verdict':'candidate','candidate_start':'2021-01-01 01:02:03','reasons':[]}}
        d['audio']=dict(d['auto'],candidate_start='2021-01-01 01:12:03')
        d['video']=dict(d['auto'])
        self.assertEqual(decide(d,{'used':'both'})['verdict'],'insufficient')
        self.assertEqual(decide(d,{'used':'video'})['verdict'],'candidate')
        self.assertEqual(d['auto']['reasons'],[])

    def test_no_sound(self):
        silent=np.zeros((FS*30,2))
        d,_=estimates(silent,None,None,50)
        self.assertFalse(d)

    def test_audio_tone(self):
        t=np.arange(100*FS)/FS
        x=np.sin(2*np.pi*100*t+np.sin(2*np.pi*t/25))
        a,snr,_=mic(x[:,None],50,2)
        expected=np.cos(2*np.pi*np.arange(3,97)/25)
        self.assertGreater(np.corrcoef(a,expected)[0,1],.998)
        self.assertGreater(snr,10)

    def test_known_camera_alias(self):
        fps=30
        t=np.arange(120*fps)/fps
        z=np.sin(2*np.pi*(100*t[:,None]+np.arange(100)/100)+np.sin(2*np.pi*t[:,None]/28))
        q=optical(z,fps,50)
        expected=np.cos(2*np.pi*np.arange(3,117)/28)
        self.assertGreater(np.corrcoef(q,expected)[0,1],.99)


if __name__=='__main__':
    unittest.main()
