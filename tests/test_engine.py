"""Independent of personal media or a large reference archive.

From the project directory run python3 -m unittest discover -s tests -v
with the app directory on PYTHONPATH. Repeat with CHRONOS_NUMPY=1.
"""
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import aperture
import bank
import bundle
import capture
import hum
import import_eu
import instrument
import light
import retrieve
import rolling
import serve
import verdict
from traces import Trace, WeakSignal

BASE = Path(__file__).resolve().parents[1]


def signal(n=45, kind='audio', **opts):
    t = np.arange(n*10)*.1
    v = 13*np.sin(.4*t) + 2.5*np.cos(1.7*t)
    info = dict(db=26, coherence=.98, method='Test', line_hz=100, harmonic=2)
    return Trace(kind, v, info, np.ones(n), 1., **opts)


class NumericTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(60055)

    def test_prefilter_edges_mask_and_units(self):
        x = self.rng.integers(-300, 301, 1019, dtype='i2')
        x[200:206] = -32768
        x[600], x[601] = 501, -501
        for sigma in [.67, .92, 1.04, 1.6]:
            taps = retrieve.fir(sigma)
            k = len(taps)//2
            y, bad = rolling.filtered(x, taps)
            r, mask = rolling.filtered(x, taps, native=False)
            np.testing.assert_array_equal(bad, mask)
            np.testing.assert_allclose(y, r, atol=6e-5)
            self.assertTrue(np.all(y[200-k:206+k] == 0))
            self.assertTrue(np.all(y[:k] == 0))
            self.assertEqual(int(bad[-1]), 8)
            self.assertAlmostEqual(float(taps.sum()), 1., places=6)

    def test_direct_formula(self):
        raw = self.rng.normal(0, 7, 302).astype('f')
        bad = np.zeros(303, 'i')
        bad[115:] = 1
        q = self.rng.normal(0, 3, 22)
        variants = (q[::-1], q*1.1)
        alpha, guard = .41, 5
        windows = np.lib.stride_tricks.sliding_window_view(raw.astype('d'), len(q))
        r = windows-windows.mean(1, keepdims=True)
        for anchor in [-1., 0., .14]:
            p, s, count = rolling.scan(raw, bad, q, alpha, guard, 1, anchor=anchor, variants=variants)
            valid = np.array([guard <= j and j+len(q)+guard <= len(raw)
                              and bad[j-guard] == bad[j+len(q)+guard] for j in range(len(windows))])
            self.assertEqual(count, int(valid.sum()))
            np.testing.assert_array_equal(p[valid], np.where(valid)[0])
            self.assertTrue(np.all(p[~valid] == -1))
            candidates = []
            for v in (q, *variants):
                center = v-v.mean()
                if anchor >= 0:
                    err = windows-v
                    costs = alpha*((r-center)**2).sum(1)+(np.diff(err, axis=1)**2).sum(1)
                    score = -costs/len(q)-anchor*alpha*err.mean(1)**2
                else:
                    def kernel(x):
                        return np.concatenate([np.sqrt(alpha)*x, np.diff(x, axis=-1)], axis=-1)
                    a, b = kernel(r), kernel(center)
                    score = a@b/(np.linalg.norm(a, axis=1)*np.linalg.norm(b))
                candidates.append(score)
            np.testing.assert_allclose(np.max(candidates, axis=0)[valid], s[valid], rtol=2e-6, atol=2e-5)

    def test_continuous_alignment(self):
        x = self.rng.normal(0, 7, 3009).astype('f')
        bad = np.zeros(len(x)+1, 'i')
        bad[410:] = 1
        bad[1908:] = 2
        for w in (6, 12, 37, 130):
            q, early, late = self.rng.normal(0, 3, (3,w))
            c = q+.35*(.5*(early+late)-q)
            d = .5*(late-early)
            windows = np.lib.stride_tricks.sliding_window_view(x.astype('d'), w)
            alpha, anchor = 3.2, .0004
            def inner(a,b):
                aa, bb = a.mean(-1, keepdims=True), b.mean(-1, keepdims=True)
                level = ((a-aa)*(b-bb)).sum(-1)
                return (alpha*(level + anchor*w*(aa*bb)[...,0]) +
                        (np.diff(a)*np.diff(b)).sum(-1))
            step = (inner(windows-c,d)/inner(d,d)).clip(-1,1)
            error = windows-c-step[:,None]*d
            scores = -inner(error,error)/w
            ok = np.zeros(len(windows), bool)
            ok[3:-3] = bad[w+6:]==bad[:-w-6]
            ok &= windows.var(1)>.04
            valid = np.flatnonzero(ok)
            args = dict(alpha=alpha,anchor=anchor,guard=3,stride=1,
                        variants=(early,late),continuous=True)
            for native in (False,True):
                p,s,n = rolling.scan(x,bad,q,native=native,**args)
                self.assertEqual(n,len(valid))
                np.testing.assert_array_equal(p[ok],valid)
                self.assertTrue(np.all(p[~ok]<0))
                np.testing.assert_allclose(s[ok],scores[ok],rtol=3e-6,atol=2e-5)
                j,v,k = rolling.scan(x,bad,q,limit=28,native=native,**args)
                self.assertEqual(n,k)
                order = np.argsort(-v)
                want = valid[np.argsort(-scores[ok])[:28]]
                np.testing.assert_array_equal(j[order],want)
                np.testing.assert_allclose(v[order],scores[want],rtol=3e-6,atol=2e-5)
        with self.assertRaises(ValueError):
            rolling.scan(x,bad,q,continuous=True,anchor=.03)
        with self.assertRaises(ValueError):
            rolling.scan(x,bad,q,continuous=True,variants=(early,late))

    def test_peak_heap_equivalence(self):
        sizes = (13, 64, 3571, 150109, 520379, 1066063) if rolling.library() else (13, 64, 3571)
        for n in sizes:
            x = self.rng.normal(0, 10, n).astype('f')
            bad = np.zeros(n+1, 'i')
            bad[n//2:] = 1
            for w, variants, anchor in [(9, 0, -1), (12, 2, .002), (89, 0, .08), (118, 2, .04), (868, 0, .03)]:
                if n<w:
                    continue
                q = self.rng.normal(0, 4, (1+variants, w))
                args = dict(alpha=2.2, guard=2, stride=5, anchor=anchor, variants=tuple(q[1:]))
                p, s, nfull = rolling.scan(x, bad, q[0], **args)
                j, v, ntop = rolling.scan(x, bad, q[0], limit=28, **args)
                ii = np.argsort(-s, kind='stable')[:28]
                self.assertEqual(nfull, ntop)
                kk = np.argsort(-v, kind='stable')
                np.testing.assert_array_equal(j[kk], p[ii])
                np.testing.assert_allclose(v[kk], s[ii], rtol=2e-6, atol=2e-5)

    def test_tied_peaks_and_all_invalid(self):
        x = np.tile(np.array([1., -1., 2., 4.], 'f'), 1000)
        bad = np.zeros(len(x)+1, 'i')
        p, _, count = rolling.scan(x, bad, x[:8], guard=0, stride=4, limit=7)
        np.testing.assert_array_equal(np.sort(p), np.arange(0, 28, 4))
        self.assertEqual(count, len(x)-7)
        p, _, count = rolling.scan(x, np.arange(len(x)+1, dtype='i'), x[:8], limit=4)
        self.assertEqual(count, 0)
        self.assertTrue(np.all(p == -1))
        with self.assertRaises(ValueError):
            rolling.scan(x, bad, x[:8], limit=-1)

    def test_month_transition(self):
        v = self.rng.integers(-30, 30, 8000, dtype='i2')
        p = retrieve.plan(signal(30))
        obs = rolling.filtered(v, retrieve.fir(p.sigma))[0]
        p.values = obs[3990:3990+len(p.values)].astype('d')
        a = SimpleNamespace(start=0, end=4000, grid='gb', load=lambda: v[:4000])
        b = SimpleNamespace(start=4000, end=8000, grid='gb', load=lambda: v[4000:])
        parts = list(bank.intervals([a,b], 68, workers=1))
        self.assertEqual(parts[1][2], 68)
        tables = [retrieve.lookup_block(piece, {'a': p})['a'] for piece in parts]
        single = retrieve.lookup_block((0, v, 0, 1), {'a': p})['a']
        tables[0].merge(tables[1])
        self.assertEqual(tables[0].count, single.count)
        self.assertEqual(tables[0].starts[tables[0].scores.argmax()], 3990-p.delay)
        self.assertEqual(single.starts[single.scores.argmax()], 3990-p.delay)
        b.start += 3600
        b.end += 3600
        self.assertEqual(list(bank.intervals([a,b], 68, workers=1))[1][2], 0)

    def test_sparse_runs(self):
        v = np.full(1200, -32768, 'i2')
        v[101:981:4] = np.arange(220)
        v[349] = -32768
        v[702] = 30
        runs = list(bank.four_second_runs(v))
        self.assertEqual([i for i, _ in runs], [101, 353, 705])
        self.assertEqual(sum(len(x) for _,x in runs), 218)
        self.assertIsNone(retrieve.sparse_plan(signal(119)))
        self.assertEqual(retrieve.sparse_plan(signal(120)).rate, .25)

    def test_lossless_storage(self):
        v = np.cumsum(self.rng.integers(-2, 3, 8000), dtype='i2')
        v[4030:4040] = -32768
        v[4982:4991] = 456
        for source in [v, v[:7999], v.astype('f')/6.7]:
            codec, data, _ = bundle.encode(source)
            for native in [True, False]:
                result = bundle.decode(codec, data, len(source), native)
                np.testing.assert_array_equal(result, source)
        with self.assertRaises(ValueError):
            bundle.decode('d4', bytes(4)+bytes([255])*6, 8)
        with self.assertRaises(ValueError):
            bundle.decode('i16', b'bad', 900)

    def test_compressed_month_overlap(self):
        x = self.rng.integers(-2,3,20000).cumsum(dtype=np.int16)
        store = bundle.Volume.__new__(bundle.Volume)
        blocks = []
        packed = {}
        for i in range(2):
            part = x[i*10000:(i+1)*10000]
            codec, raw, _ = bundle.encode(part)
            self.assertEqual(codec, 'd4')
            packed[i] = raw
            row = dict(start=i*10000,end=(i+1)*10000,grid='gb',member=i,codec=codec)
            blocks.append(bank.Block('gb',row['start'],row['end'],(store,row)))
        store.read = lambda key,max_size: packed[key]
        for margin,begin,end in [(100,0,20000),(68,9939,10017),(0,56,12345)]:
            parts = list(bank.intervals(blocks,margin,begin,end))
            self.assertEqual(len(parts),2)
            self.assertEqual(parts[1][2],min(margin,10000-begin))
            for start,samples,_,hz in parts:
                self.assertEqual(hz,1)
                np.testing.assert_array_equal(samples,x[int(start):int(start)+len(samples)])
        with self.assertRaises(ValueError):
            store.load(blocks[0].desc[1],out=x[:1000])
        with self.assertRaises(ValueError):
            store.load(blocks[0].desc[1],out=x[::2])

    def test_learned_inference(self):
        for wide, name in [(False, 'selftest'), (True, 'bands_check')]:
            with np.load(BASE/'tests'/(name+'.npz'), allow_pickle=False) as data:
                inputs = data['features']
                targets = data['output'][:, :, 0]
                for x, y in zip(inputs, targets):
                    np.testing.assert_allclose(aperture.infer(x, wide), y, atol=3e-6, rtol=1e-5)


class SafeguardTests(unittest.TestCase):
    def test_options(self):
        self.assertEqual(instrument.parse_options({})['grid'], 'eu')
        for d in [None, dict(grid='world'), dict(offset=True), dict(seconds=901),
                  dict(seconds='20'), {'from': '2025-02-29'}, {'to': '2020-02-29', 'from': '2021-01-01'}]:
            with self.assertRaises(ValueError):
                instrument.parse_options(d)

    def test_dst(self):
        from datetime import datetime
        stamps = np.array([bank.epoch(datetime(2024,m,d,h,15)) for m,d,h in
                           [(1,10,8), (7,10,8), (3,31,2), (10,27,2)]])
        result = import_eu.utc_seconds(stamps, 2024, 'de')
        np.testing.assert_array_equal(result, [stamps[0]-3600, stamps[1]-7200, 0, 0])

    def test_silence_and_short_input(self):
        for n in [7, 60]:
            with self.assertRaises(WeakSignal):
                hum.estimate(np.zeros((n*capture.FS, 1), np.float32))
        a = np.zeros((300, 64, 32), 'u2')
        with self.assertRaises(WeakSignal):
            light.estimate(a, np.arange(len(a))/30)
        with self.assertRaises(WeakSignal):
            light.estimate(a, np.r_[np.arange(100)/30, np.arange(100,300)/30+1.])

    def test_cancel_before_decode(self):
        event = threading.Event()
        event.set()
        with self.assertRaises(capture.Cancelled):
            instrument.analyze(demo='tone', cancel=event)

    def test_range_validation(self):
        self.assertEqual(serve.layout(None, 100, False), [(0, 100)])
        valid = [[0, 30], [1000, 1020]]
        self.assertEqual(serve.layout(valid, 50, True), valid)
        for inputs in [valid[::-1], [[0, 30], [29, 49]], [[0, 30], [True, 21]],
                       [[1, 31], [60, 80]], [[0, 30], [80, 90]], [[0, 30], [2**48, 2**48+20]]]:
            with self.assertRaises(ValueError):
                serve.layout(inputs, 50, True)
        with self.assertRaises(ValueError):
            serve.layout(valid, 50, False)

    def test_missing_region(self):
        with tempfile.TemporaryDirectory() as folder:
            result = instrument.compare({'audio': signal()}, {}, Path(folder))
        self.assertEqual(result['decision']['verdict'], 'insufficient')
        self.assertNotIn('candidate_start_utc', result['decision'])
        json.dumps(result, allow_nan=False)

    def test_two_fine_measurements_preserve_both_searches(self):
        readings = {k:signal(24,k,sigma=.56) for k in ('audio','video')}
        qs, agreement = verdict.queries(readings)
        self.assertEqual(set(qs), {'audio','video'})
        self.assertGreater(agreement,.99)
        for key in readings:
            self.assertIs(qs[key], readings[key])
        a = signal(35,'audio')
        v = signal(35,'video')
        qs, agreement = verdict.queries({'audio':a, 'video':v})
        self.assertIn('both',qs)

    def test_shared_ramp_cannot_rescue_weak_matches(self):
        # Regression from the Nordic-to-GB 45 s control. Excellent agreement
        # and a plausible fused fit cannot erase the separate margin checks.
        traces = {key: signal(45, key) for key in ('audio','video','both')}
        fake = {}
        for key, q in traces.items():
            s = dict(distinct=40, bias=-1.1, variation=11.2, correlation=.995,
                     top=-3., changes=.97, halves=[.97,.94], fit=1.075,
                     separation=.4 if key=='audio' else .60 if key=='video' else 1.9,
                     tail_gap=2.3)
            if key=='video':
                s.update(regional_support=27.5, regional_margin=.54, slow_margin=.29,
                         slow_support=1., detail_support=.006, detail_margin=.398)
            fake[key] = dict(start=1200., grid='gb', count=2_000_000, plan=retrieve.plan(q), stats=s)
        tables = {'gb': {k: SimpleNamespace(plan=m['plan']) for k,m in fake.items()}}
        with patch.object(verdict, 'combined', side_effect=list(fake.values())):
            report = verdict.evaluate(tables)
        self.assertTrue(report['agreement'])
        self.assertFalse(report['accepted'])
        self.assertIn(verdict.MULTISCALE, report['matches']['video']['reasons'])
        self.assertFalse(report['matches']['both']['accepted'])

    def test_conflicting_clocks(self):
        a = dict(accepted=True, best=dict(grid='gb', start=1800.), matches={})
        b = dict(accepted=True, best=dict(grid='de', start=9300.), matches={})
        with patch.object(verdict, 'evaluate', side_effect=[a,b]):
            report = verdict.across_rates({}, {'audio': object()})
        self.assertFalse(report['accepted'])
        self.assertEqual(report['reasons'], [verdict.CADENCE_CONFLICT])


if __name__ == '__main__':
    unittest.main()
