"""Decoder clock, data minimisation and sparse-upload regression tests.

CPU fixtures are generated locally. Optional Apple and Node tests skip on
machines without the corresponding software.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np

import apple
import capture


ROOT = Path(__file__).resolve().parents[1]


def ffmpeg(*args):
    subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', *args], check=True,
                   timeout=45, stdin=subprocess.DEVNULL)


def read_range(path, options):
    code = r"""
    const fs = require('fs');
    const {prepare} = require(process.argv[1]);
    const file = new Blob([fs.readFileSync(process.argv[2])]);
    prepare(file, JSON.parse(process.argv[3]), 1000000).then(out=>{
      console.log(JSON.stringify({n:out.body.size, slices:out.ranges||null}));
    });
    """
    cmd = ['node', '-e', code, str(ROOT/'web/excerpt.js'), str(path), json.dumps(options)]
    packed = json.loads(subprocess.check_output(cmd, timeout=30))
    return packed['n'], packed['slices']


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'local FFmpeg required')
class MovieTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.movie = cls.root/'1990-01-03T000000Z.mp4'
        cls.wav = cls.root/'sample.wav'
        encoders = subprocess.check_output(['ffmpeg', '-v', 'error', '-encoders'], timeout=10)
        if b'libx264 ' not in encoders:
            raise unittest.SkipTest('Needs x264 for generation of the local test movie')
        # Programmed cadence change at 12 s. Both streams continue for 40 s.
        ffmpeg('-f','lavfi','-i','testsrc2=s=480x270:r=30:duration=40',
               '-f','lavfi','-i','sine=frequency=302:duration=40:sample_rate=48000',
               '-vf',r"select='lt(t,12)+not(mod(n,2))'",'-fps_mode','vfr',
               '-c:v','libx264','-preset','ultrafast','-threads','3','-g','60','-crf','18',
               '-c:a','aac','-metadata','creation_time=2004-01-01T04:05:06Z',
               '-metadata','title=Unused label',str(cls.movie))
        ffmpeg('-f','lavfi','-i','anoisesrc=color=pink:duration=60:seed=4591',
               '-c:a','pcm_s16le','-ac','2','-ar','48000',str(cls.wav))

    def test_metadata_and_clock(self):
        streams, duration = capture.describe(self.movie)
        self.assertAlmostEqual(duration, 40, delta=.06)
        self.assertEqual(set(streams), {'audio', 'video'})
        for value in ('1990', '2004', 'Unused', 'title', 'tags', 'filename', 'creation_time'):
            self.assertNotIn(value, json.dumps(streams))
        tiles, pts = capture.decode(self.movie, streams['video'], 10, 4)
        self.assertEqual(tiles.shape, (90,64,32))
        np.testing.assert_allclose(pts, np.r_[np.arange(60)/30, 2+np.arange(30)/15], atol=1e-8)
        self.assertGreater(float(np.std(tiles)), 500)

    @unittest.skipUnless(apple.available(), 'optional macOS decoder is unavailable')
    def test_apple_parity(self):
        with patch.dict(os.environ, {'CHRONOS_SOFTWARE':''}), tempfile.TemporaryFile() as f:
            with self.movie.open('rb') as src:
                shutil.copyfileobj(src, f)
            stream = capture.describe(f)[0]['video']
            for start in [0, 10, 17]:
                raw = apple.frames(f, stream, start, 4, capture.execute)
                self.assertIsNotNone(raw)
                with patch.dict(os.environ, {'CHRONOS_SOFTWARE':'1'}):
                    cpu = capture.decode(f, stream, start, 4)
                for a, b in zip(raw, cpu):
                    np.testing.assert_array_equal(a, b)

    def test_fallbacks(self):
        st = capture.describe(self.movie)[0]['video']
        bad = dict(st, codec_name='vp9')
        self.assertFalse(apple.eligible(bad))
        with patch.object(apple, 'eligible', return_value=True):
            with self.movie.open('rb') as f:
                self.assertIsNone(apple.frames(f, st, 0, 3, lambda *args: (b'broken', b'')))
                rows = np.zeros(91, dtype=apple.TILE)
                rows['seconds'] = np.linspace(0, 3, 91)
                rows['seconds'][4] = np.nan
                self.assertIsNone(apple.frames(f, st, 0, 3, lambda *args: (rows.tobytes(), b'')))
        with patch.object(apple, 'frames', return_value=None):
            pixels, _ = capture.decode(self.movie, st, 0, 2)
            self.assertEqual(len(pixels), 60)
        with self.assertRaises(ValueError):
            capture.decode(self.movie, dict(st, width=123456), 0, 4)

    def test_cancellation(self):
        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(capture.Cancelled):
            capture.describe(self.movie, cancel)
        st = capture.describe(self.movie)[0]
        for kind in ('video', 'audio'):
            with self.assertRaises(capture.Cancelled):
                capture.decode(self.movie, st[kind], 2, 1, cancel)

    @unittest.skipUnless(shutil.which('node'), 'requires Node 18 or newer')
    def test_sparse_movie_and_wave(self):
        major = int(subprocess.check_output(['node','-p','process.versions.node.split(".")[0]']))
        if major < 18:
            self.skipTest('requires Node 18 or newer')
        for path in (self.movie, self.wav):
            offset, seconds = 21, 8
            n, ranges = read_range(path, dict(offset=offset, seconds=seconds))
            self.assertTrue(ranges, path.suffix)
            self.assertLess(n, path.stat().st_size*.94)
            self.assertEqual(n, sum(j-i for i,j in ranges))
            self.assertEqual(ranges[-1][-1], path.stat().st_size)
            with tempfile.TemporaryFile() as temp, path.open('rb') as src:
                for i, j in ranges:
                    temp.seek(i)
                    src.seek(i)
                    temp.write(src.read(j-i))
                self.assertEqual(capture.describe(temp), capture.describe(path))
                for kind, stream in capture.describe(path)[0].items():
                    full = capture.decode(path, stream, offset, seconds)
                    thin = capture.decode(temp, stream, offset, seconds)
                    if kind == 'audio':
                        np.testing.assert_array_equal(full, thin)
                    else:
                        np.testing.assert_array_equal(full[0], thin[0])
                        np.testing.assert_array_equal(full[1], thin[1])

    @unittest.skipUnless(shutil.which('node'), 'requires Node 18 or newer')
    def test_unsafe_table_uses_original(self):
        if int(subprocess.check_output(['node','-p','process.versions.node.split(".")[0]'])) < 18:
            self.skipTest('requires Node 18 or newer')
        bad = self.root/'truncated.mp4'
        content = self.movie.read_bytes()[:-16]
        bad.write_bytes(content)
        self.assertEqual(read_range(bad, dict(offset=21, seconds=8)), (len(content), None))


if __name__ == '__main__':
    unittest.main()
