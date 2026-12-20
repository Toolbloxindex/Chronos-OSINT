"""Loopback integration tests using an invented archive and a synthetic WAV."""
import http.client
from io import BytesIO
import json
from pathlib import Path
from contextlib import closing
import secrets
import shutil
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np
from scipy.io import wavfile

import serve


def fixture(folder):
    rng = np.random.default_rng(1327554)
    y = rng.normal(size=31*86400)
    y = np.rint(np.convolve(y, [2,3,4,5,4,3,2], mode='same')).astype('<i2')
    (folder/'gb').mkdir()
    np.savez(folder/'gb/2019-05.npz', y=y)
    fs = 16000
    t = np.arange(fs*60)/fs
    pos = 2*86400+12345
    phase = np.cumsum(50+.001*np.interp(t, np.arange(60)+.5, y[pos:pos+60]))*2*np.pi/fs
    x = .07*np.sin(4*phase)+.014*np.cos(2*phase)
    buf = BytesIO()
    wavfile.write(buf, fs, np.rint(32768*x).astype('<i2'))
    return buf.getvalue()


class LocalServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.folder = folder = Path(tmp.name)
        cls.wav = fixture(folder)
        uploads = folder/'staging'
        uploads.mkdir(mode=0o700)
        state = serve.Service()
        state.data = folder
        for scope in (patch.object(serve, 'ROOT', uploads), patch.object(serve, 'state', state)):
            scope.start()
            cls.addClassCleanup(scope.stop)
        state.sparse = serve.sparse_storage()
        cls.site = serve.Site(('127.0.0.1', 0), serve.Handler)
        cls.addClassCleanup(cls.site.server_close)
        worker = threading.Thread(target=cls.site.serve_forever, kwargs=dict(poll_interval=.03), daemon=True)
        worker.start()
        cls.addClassCleanup(cls.site.shutdown)
        cls.port = cls.site.server_port
        cls.hdr = {'X-Chronos': serve.TOKEN}

    def query(self, method='GET', path='/', headers=None, data=None):
        with closing(http.client.HTTPConnection('127.0.0.1', self.port, timeout=10)) as c:
            c.request(method, path, body=data, headers=headers or {})
            r = c.getresponse()
            return r.status, dict(r.headers), r.read()

    def test_privacy(self):
        headers = {'Sec-Fetch-Site':'cross-site', 'Sec-Fetch-Mode':'navigate', 'Sec-Fetch-Dest':'document'}
        status, response, data = self.query(headers=headers)
        self.assertEqual(status, 200)
        self.assertEqual(response['Cache-Control'], 'no-store')
        self.assertEqual(response['X-Frame-Options'], 'DENY')
        self.assertIn("connect-src 'self'", response['Content-Security-Policy'])
        self.assertIn(serve.TOKEN.encode(), data)
        self.assertNotIn(b'__LOCAL_TOKEN__', data)
        for headers in ({}, {'X-Chronos': 'fake'}, {**headers, **self.hdr},
                        {**self.hdr, 'Origin': 'http://example.org'},
                        {**self.hdr, 'Host':'example.org'}):
            self.assertEqual(self.query(path='/api/config', headers=headers)[0], 403)
        self.assertEqual(self.query(path='/../app/serve.py')[0], 404)
        self.assertEqual(self.query(path='/api/config', headers=self.hdr)[0], 200)

    def test_public_benchmarks_contain_no_session_token(self):
        headers = {'Sec-Fetch-Site':'cross-site', 'Sec-Fetch-Mode':'navigate', 'Sec-Fetch-Dest':'document'}
        code, response, data = self.query(path='/benchmarks', headers=headers)
        self.assertEqual(code, 200)
        self.assertIn(b'Chronos', data)
        self.assertNotIn(serve.TOKEN.encode(), data)
        self.assertIn("connect-src 'self'", response['Content-Security-Policy'])
        self.assertEqual(self.query(path='/benchmarks.json', headers=headers)[0], 403)
        self.assertEqual(self.query(path='/research/benchmarks.json')[0], 404)
        for ext in ('css','js'):
            code, _, data = self.query(path='/benchmarks.'+ext)
            self.assertEqual(code, 200)
            self.assertNotIn(serve.TOKEN.encode(), data)
        if not (serve.STATIC/'benchmarks.json').exists():
            return
        code, _, raw = self.query(path='/benchmarks.json')
        self.assertEqual(code,200)
        rows = json.loads(raw)['rows']
        self.assertTrue(rows)
        self.assertNotIn(b'/Users/',raw)
        for row in rows:
            self.assertEqual(row['agree']+row['disagree']+row['withheld'],row['total'])
            if row['exclusion']:
                self.assertLessEqual(row['after_exclusion'],row['exclusion_trials'])
        code, _, csv = self.query(path='/benchmarks.csv')
        self.assertEqual(code,200)
        self.assertEqual(len(csv.splitlines()),len(rows)+1)

    def test_validation(self):
        job = '/api/jobs/'+secrets.token_hex(16)
        self.assertEqual(self.query('POST', job, data=b'file')[0], 403)
        for opts in ([], {'seconds': 1}, {'mode':'unknown'}, {'companion_bytes':12},
                     {'ranges':[[0,99], [200,240]]}, {'demo':'room'}):
            status = self.query('POST', job, {**self.hdr, 'X-Options': json.dumps(opts)}, b'input')[0]
            self.assertEqual(status, 400, opts)
        self.assertEqual(self.query('GET', job, self.hdr)[0], 404)

    def upload(self, opts):
        job = '/api/jobs/'+secrets.token_hex(16)
        data = self.wav
        if 'ranges' in opts:
            data = b''.join(data[i:j] for i,j in opts['ranges'])
        code, _, body = self.query('POST', job, {**self.hdr, 'X-Options': json.dumps(opts)}, data)
        self.assertEqual(code, 202, body)
        end = time.monotonic()+15
        while True:
            status, _, body = self.query('GET', job, self.hdr)
            self.assertEqual(status, 200)
            state = json.loads(body)
            if state['state'] not in ('working','upload'):
                break
            self.assertLess(time.monotonic(), end)
            time.sleep(.025)
        self.assertEqual(state['state'], 'done', state.get('message'))
        self.assertNotIn(str(self.folder).encode(), body)
        self.assertEqual(list(serve.ROOT.iterdir()), [])
        self.assertEqual(self.query('DELETE', job, self.hdr)[0], 200)
        self.assertEqual(self.query('GET', job, self.hdr)[0], 404)
        return state['result']

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'local FFmpeg required')
    def test_anonymous_trial(self):
        opts = {'mode':'audio', 'grid':'gb', 'seconds':31, 'offset':7}
        data = self.upload(opts)
        self.assertEqual(data['decision'].get('candidate_start_utc'), '2019-05-03T03:25:45Z', data['decision'])
        if serve.state.sparse:
            thin = self.upload(dict(opts, ranges=[[0, 32000], [64000, 1600000],
                                                   [len(self.wav)-1000, len(self.wav)]]))
            self.assertEqual(thin['decision'], data['decision'])
            self.assertEqual(thin['diagnostics'], data['diagnostics'])
        absent = self.upload({**opts, 'from':'2019-06-01'})
        self.assertEqual(absent['decision']['verdict'], 'insufficient')
        self.assertNotIn('candidate_start_utc', absent['decision'])


if __name__ == '__main__':
    unittest.main()
