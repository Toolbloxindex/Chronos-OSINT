"""FDR parsing and quality rules with an invented frequency trace."""
from datetime import datetime
import hashlib
from io import BytesIO
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
import dublin


class DublinTests(unittest.TestCase):
    def test_gps_tracking(self):
        counts = np.array([3,5,4,3,1,0,2,4,1,-1,3,6])
        np.testing.assert_array_equal(dublin.locked(counts),[0,1,1,1,1,0,0,1,1,0,0,1])

    def test_compressed_members_and_integrity(self):
        target = BytesIO()
        with ZipFile(target, 'w') as stream:
            stream.writestr('folder/', b'')
            stream.writestr('folder/sample.txt', b'first\nsecond\n', compress_type=ZIP_DEFLATED)
        msg = target.getvalue()
        source = dublin.Sequence(msg[i:i+7] for i in range(0,len(msg),7))
        self.assertEqual(list(dublin.members(source)), [b'first\nsecond\n'])
        source.verify(len(msg), hashlib.sha256(msg).hexdigest())
        with self.assertRaises(ValueError):
            source.verify(len(msg),'bad')

    @unittest.skipUnless(shutil.which('clang++') or shutil.which('g++'), 'optional importer needs C++17')
    def test_fields_and_gaps(self):
        with tempfile.TemporaryDirectory() as work:
            fn = dublin.reader(work)
            def second(at, n, offset=50, date=10115):
                return ''.join(f'1015 {date:06d} {at:06d} {i:2d} {"05" if i==3 else "49.5010"} '
                               f'50.{offset:04d} 230.0000 1.2345\n'
                               for i in range(1,n+1)).encode()
            data = second(0,10)+second(1,8)+second(2,7)+second(82,9)+second(3,10,date=10015)
            y = np.full(dublin.DAY, dublin.BAD, 'i2')
            gps = np.full(1440,127,'i1')
            qa = dict(lines=0, parsed=0, units={}, bad_date=0, overlap=0, conflict=0)
            dublin.accumulate(data, fn, datetime(2015,1,1),y,gps,qa)
            self.assertEqual(gps[0],5)
            self.assertEqual(qa['bad_date'],10)
            self.assertEqual(list(y[:4]), [5,5,dublin.BAD,dublin.BAD])
            self.assertEqual((y!=dublin.BAD).sum(),2)
            dublin.accumulate(second(1,10,90),fn,datetime(2015,1,1),y,gps,qa)
            self.assertEqual(y[1],dublin.CONFLICT)
            self.assertEqual(qa['conflict'],1)


if __name__ == '__main__':
    unittest.main()
