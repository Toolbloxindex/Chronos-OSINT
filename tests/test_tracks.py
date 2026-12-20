"""Each detected stream should have a useful, privacy-safe explanation."""
from types import SimpleNamespace
import unittest

import instrument
import verdict


class TrackStatusTest(unittest.TestCase):
    def test_weak_and_excluded(self):
        media = {'streams':['audio','video']}
        audio = SimpleNamespace(quality=.11,info={'db':.2})
        decision = {'verdict':'insufficient'}
        report = {'decision':decision,'channels':{}}
        r = instrument.track_status(media,'audio',{'audio':audio},{},report)
        self.assertIn('0.20 dB',r['audio']['detail'])
        self.assertIn('1.5 dB',r['audio']['detail'])
        self.assertEqual('Excluded',r['video']['label'])
        self.assertNotIn('both',r)

    def test_measurement_and_reference_are_distinct(self):
        media = {'streams':['audio','video']}
        audio = SimpleNamespace(quality=.60,info={'db':8.})
        report = {'decision':{'verdict':'insufficient'},'channels':{}}
        r = instrument.track_status(media,'auto',{'audio':audio},{'video':'No light detected.'},report)
        self.assertEqual('No comparison',r['audio']['label'])
        self.assertEqual('No measurement',r['video']['label'])
        self.assertEqual('No light detected.',r['video']['detail'])

    def test_conflict_and_support(self):
        media = {'streams':['audio','video']}
        report = {'decision':{'verdict':'insufficient'},'channels':{
            'audio':{'passed':True,'corroborated':False},
            'video':{'passed':True,'corroborated':False}}}
        r = instrument.track_status(media,'auto',{},{},report)
        self.assertEqual({'Conflict'},set(x['label'] for x in r.values()))
        report['decision']['verdict'] = 'candidate'
        report['channels']['audio']['corroborated'] = True
        report['channels']['video'].update(passed=False,reasons=['Too close.'])
        r = instrument.track_status(media,'auto',{},{},report)
        self.assertEqual('Supported jointly',r['audio']['label'])
        self.assertEqual('Inconclusive',r['video']['label'])
        self.assertEqual('Too close.',r['video']['detail'])

    def test_real_causes_are_distinct(self):
        media = {'streams':['audio','video']}
        report = {'decision':{'verdict':'insufficient'},'channels':{
            'audio':{'passed':False,'reasons':[verdict.OTHER]},
            'video':{'passed':False,'reasons':[verdict.WEAK,verdict.OTHER]}}}
        r = instrument.track_status(media,'auto',{},{},report)
        self.assertEqual('Ambiguous',r['audio']['label'])
        self.assertEqual('Weak signal',r['video']['label'])
        self.assertIn('light',r['video']['detail'])


if __name__ == '__main__':
    unittest.main()
