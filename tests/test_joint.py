"""An agreement can support a near miss. A conflict still vetoes it."""
import unittest

import numpy as np

from traces import Trace
import instrument
import retrieve
import verdict


def pair(n=60):
    rng = np.random.default_rng(413)
    x = np.arange(n*10)*.1
    y = 6*np.cos(.42*x)+2*np.sin(1.37*x)
    stats = dict(correlation=.995, changes=.93, fit=.62, halves=[.99,.98],
                 gain=.97, bias=.2, variation=4., separation=1.1, tail_gap=1.40,
                 frequency_margin=.85, phase_margin=.5, phase_deficit=.1,
                 clock_bias_mhz=.3, overtone_margin=127., overtone_deficit=.12)
    def single(kind, signal):
        m = kind=='audio'
        info = dict(method='Control',harmonics=[2,4,8],db=23.,coherence=.91,line_hz=100)
        t = Trace(kind,signal,info,np.ones(n),.87,
                  spectrum=(None,) if m else None, optical=None if m else signal)
        return dict(plan=retrieve.plan(t),reasons=[verdict.OTHER], grid='de',
                    start=120000.,stats=dict(stats),count=1000000,kind=kind,
                    required=1.18,required_tail=1.54,accepted=False)
    return single('audio',y),single('video',y+rng.normal(0,.01,len(y)))


class PairTests(unittest.TestCase):
    def test_credit_has_limits(self):
        for n in (44,45,75):
            a,v=pair(n)
            self.assertEqual(verdict.paired_support(a,v),n>=45)
        for setting,bad in [('grid','gb'),('start',120004.),('reasons',[verdict.WEAK])]:
            self.assertFalse(verdict.paired_support(a,dict(v,**{setting:bad})))
        for criterion,value in [('overtone_margin',4.),('phase_deficit',11.),
                                ('phase_margin',.10),('changes',.4),('fit',2.),
                                ('separation',.92),('halves',[.99,.81])]:
            self.assertFalse(verdict.paired_support(dict(a,stats=dict(a['stats'],**{criterion:value})),v))
        joint = dict(v,start=130000.)
        self.assertFalse(verdict.paired_support(a,v,joint))
        v['plan'].trace.info['moving']=True
        self.assertFalse(verdict.paired_support(a,v))

    def test_same_ramp_different_fluctuations(self):
        a,v=pair()
        t = np.arange(600)*.1
        a['plan'].trace.y = t+np.cos(t)
        v['plan'].trace.y = t-np.cos(t)
        self.assertGreater(verdict.agreement(a['plan'].trace,v['plan'].trace)[4],.99)
        self.assertFalse(verdict.paired_support(a,v))

    def test_original_thresholds_disclosed(self):
        a,_=pair()
        a.update(accepted=True,reasons=[],corroborated=True,support_fraction=verdict.PAIR_FRACTION)
        row=instrument.compact(a,0)
        self.assertEqual(row['gap_reduction_pct'],15)
        self.assertAlmostEqual(row['required_gap'],1.18*.85,3)
        del a['support_fraction']
        self.assertEqual(instrument.compact(a,0)['gap_reduction_pct'],30)


if __name__=='__main__':
    unittest.main()
