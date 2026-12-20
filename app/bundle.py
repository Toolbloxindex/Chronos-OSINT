"""Lossless and portable Chronos reference volumes.

A volume is a ZIP file. Its index contains UTC bounds, array codec,
measurement count and checksum for each measured month or study day.
Sequential int16 mHz deltas in [-8,7] fit in a nibble. A position and full
delta preserve every outlier and missing-value transition bit for bit.
Non-smooth and higher-rate float blocks use ordinary lossless deflate.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
from zipfile import ZipFile, BadZipFile, ZIP_DEFLATED, ZIP_STORED

import numpy as np
import halves
import rolling
from archive import GRIDS, DEFAULT
from grids import DATA, month_len

NAME = 'Chronos.grid'
FORMAT = 'chronos.references.v1'
LIMIT = 31*86400


def encode(y):
    """Return a codec name, raw member contents and ZIP compression mode."""
    if y.ndim != 1 or not 1 <= len(y) <= LIMIT:
        raise ValueError('Invalid array size for packing.')
    if y.dtype.kind == 'f' and y.dtype.itemsize == 4:
        return 'f32', y.astype('<f4', copy=False).tobytes(), ZIP_DEFLATED
    if y.dtype.kind != 'i' or y.dtype.itemsize != 2:
        raise ValueError('Expected int16 or float32 reference data.')
    y = np.asarray(y, dtype='<i2')
    d = np.diff(y, prepend=np.int16(0)).astype('<i2')
    ix = np.flatnonzero((d < -8) | (d > 7)).astype('<u4')
    if len(y) % 8 or len(ix) > .045*len(y):
        return 'i16', y.tobytes(), ZIP_DEFLATED
    low = ((d[::2] & 15) | ((d[1::2] & 15) << 4)).astype('u1')
    data = low.tobytes()+ix.tobytes()+d[ix].tobytes()
    # Sparse or largely empty months compress well even after differencing.
    mode = ZIP_DEFLATED if np.count_nonzero(low) < .33*len(low) else ZIP_STORED
    return 'd4', data, mode


def decode(codec, data, n, native=True, *, out=None):
    """Bound all dimensions before handing buffers to the optional library."""
    if not isinstance(n, int) or not 1 <= n <= LIMIT:
        raise ValueError('Invalid reference dimensions.')
    if codec in ('f32', 'i16'):
        dtype = np.dtype('<f4' if codec == 'f32' else '<i2')
        if len(data) != n*dtype.itemsize:
            raise ValueError('Incomplete reference block.')
        if out is not None:
            raise ValueError('Direct decoding requires compressed integer samples.')
        return np.frombuffer(data, dtype).astype(dtype.newbyteorder('='), copy=False)
    m, rem = divmod(len(data)-n//2, 6)
    if codec != 'd4' or n % 8 or rem or not 0 <= m <= n:
        raise ValueError('Invalid compressed reference block.')
    low = np.frombuffer(data, 'u1', n//2)
    ix = np.frombuffer(data, '<u4', m, offset=n//2)
    extra = np.frombuffer(data, '<i2', m, offset=n//2+4*m)
    if out is not None and not (isinstance(out, np.ndarray) and out.shape == (n,)
            and out.dtype == np.int16 and out.flags.c_contiguous and out.flags.aligned
            and out.flags.writeable):
        raise ValueError('Invalid decompression buffer.')
    dest = np.empty(n, dtype=np.int16) if out is None else out
    if native and sys.byteorder == 'little' and (lib := rolling.library()):
        if lib.expand_delta(low, n, ix, extra, m, dest):
            raise ValueError('Invalid reference index.')
    else:
        if np.any(ix >= n):
            raise ValueError('Invalid reference index.')
        dest[::2], dest[1::2] = low & 15, low >> 4
        np.bitwise_xor(dest, 8, out=dest)
        dest -= 8
        dest[ix] = extra
        np.cumsum(dest, dtype=np.int16, out=dest)
    return dest


def volume(root=DEFAULT):
    root = Path(root)
    if root.is_file():
        return root
    folder = DATA if root == DEFAULT else root
    path = folder / NAME
    return path if path.is_file() else None


class Volume:
    """Immutable indexed data. No entry is extracted into the filesystem."""
    def __init__(self, path):
        self.file = ZipFile(path)
        try:
            self.info = json.loads(self.read('index.json', 4_000_000))
            if self.info.get('format') != FORMAT:
                raise ValueError('Unsupported reference volume version.')
            self.rows = {k: [] for k in GRIDS}
            for row in self.info['blocks']:
                g = row['grid']
                a, b = row['start'], row['end']
                if g not in GRIDS or type(a) is not int or type(b) is not int or not 0 <= a < b <= 4102444800:
                    raise ValueError('Invalid reference bounds.')
                t = datetime.fromtimestamp(a, timezone.utc)
                if g == 'kr':
                    valid = b-a == 86400 and row['codec'] == 'f32'
                else:
                    valid = (t.day == 1 and a % 86400 == 0 and b-a == month_len(t.year, t.month)
                             and row['codec'] in ('d4', 'i16'))
                if not valid or (self.rows[g] and self.rows[g][-1]['end'] > a):
                    raise ValueError('Wrong duration, type or overlapping references.')
                if 'half_seconds' in row:
                    count = row['half_seconds']
                    if (g not in ('nordic','ie') or type(count) is not int
                            or not 0 < count <= b-a or not isinstance(row.get('half_sha256'),str)):
                        raise ValueError('Unexpected subsecond reference metadata.')
                self.rows[g].append(row)
            self.coverage = json.loads(self.read('coverage.json', 4_000_000))
        except Exception:
            self.file.close()
            raise

    def read(self, name, maximum):
        info = self.file.getinfo(name)
        if info.file_size > maximum or info.compress_type not in (ZIP_DEFLATED, ZIP_STORED):
            raise ValueError('Invalid reference member.')
        try:
            return self.file.read(info)  # ZIP verifies CRC on every access
        except BadZipFile as exc:
            raise ValueError('Reference checksum failed. Restore the original archive.') from exc

    def half_day(self, row, index):
        if not row.get('half_seconds') or not 0<=index<(row['end']-row['start'])//86400:
            raise ValueError('No matching day of subsecond observations.')
        data = self.read(f"{row['member']}.h/{index}",86400)
        code = np.frombuffer(data,dtype='u1')
        if len(code)!=86400 or code.max()>halves.MAXCODE:
            raise ValueError('Damaged subsecond reference.')
        return code

    def load(self, row, validate=False, *, out=None):
        n = (row['end']-row['start'])*(10 if row['grid'] == 'kr' else 1)
        data = self.read(row['member'], 4*n)
        arr = decode(row['codec'], data, n, out=out)
        if validate and signature(arr) != row['sha256']:
            raise ValueError('Decoded values differ from their source.')
        return arr


@lru_cache(maxsize=3)
def _load(path, identity):
    return Volume(path)


def open_volume(path):
    path = Path(path).resolve()
    st = path.stat()
    return _load(path, (st.st_ino, st.st_mtime_ns, st.st_size))


def corrections(root=DEFAULT):
    """Intervals with native measurements but an estimated archive clock."""
    if (path := volume(root)) is not None:
        return open_volume(path).info.get('corrections', [])
    folder = DATA if root == DEFAULT else Path(root)
    meta = folder/'weti'/'intervals.json'
    return json.loads(meta.read_text()) if meta.is_file() else []


def signature(arr):
    return hashlib.sha256(arr.astype(arr.dtype.newbyteorder('<'), copy=False)).hexdigest()


def verify(path):
    book = Volume(path)
    count = 0
    try:
        for rows in book.rows.values():
            for row in rows:
                raw = book.load(row, True)
                count += len(raw)
                if row.get('half_seconds'):
                    code = np.concatenate([book.half_day(row,i) for i in range(len(raw)//86400)])
                    if (np.count_nonzero(code)!=row['half_seconds'] or signature(code)!=row['half_sha256']
                            or np.any((code>0)&((raw < -500)|(raw > 500)))):
                        raise ValueError('Subsecond reference verification failed.')
        if not count:
            raise ValueError('Empty reference volume.')
        return count
    finally:
        book.file.close()


def pack(source, dest, notes=None, replace=False):
    from bank import blocks, catalog, utc
    dest = Path(dest)
    if dest.exists() and not replace:
        raise FileExistsError('Refusing to overwrite an existing reference volume without --replace.')
    if volume(source) is not None and volume(source).resolve() == dest.resolve():
        raise ValueError('Use an unpacked source or a different destination.')
    dest.parent.mkdir(parents=True, exist_ok=True)
    records = []
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        interim = Path(tmp)/NAME
        with ZipFile(interim, 'w', compression=ZIP_STORED, allowZip64=True) as out:
            for grid in GRIDS:
                for block in blocks(grid, source):
                    if shutil.disk_usage(dest.parent).free < 2_200_000_000:
                        raise OSError('Insufficient free space to finish this reference volume.')
                    raw = block.load()
                    codec, data, mode = encode(raw)
                    if signature(decode(codec, data, len(raw))) != signature(raw):
                        raise ValueError('Lossless compression check failed.')
                    member = f"{grid}/{utc(block.start).date().isoformat()}.{codec}"
                    records.append(dict(grid=grid, member=member, start=block.start, end=block.end,
                                        codec=codec, sha256=signature(raw)))
                    out.writestr(member, data, compress_type=mode)
                    if block.has_detail:
                        pieces = block.detail()
                        code = np.concatenate([pieces[k] for k in range(len(raw)//86400)])
                        amount = int(np.count_nonzero(code))
                        if amount:
                            records[-1].update(half_seconds=amount,half_sha256=signature(code))
                            for k,day in pieces.items():
                                kind = ZIP_STORED if np.count_nonzero(day)>72000 else ZIP_DEFLATED
                                out.writestr(f"{member}.h/{k}",day.tobytes(),compress_type=kind)
                print(grid, len(records), 'total blocks', out.fp.tell()//1_000_000, 'MB', flush=True)
            out.writestr('index.json', json.dumps(dict(format=FORMAT, blocks=records,
                                                       corrections=corrections(source)), indent=2))
            out.writestr('coverage.json', json.dumps(catalog(source), separators=(',', ':')))
            if notes:
                out.writestr('SOURCES.md', Path(notes).read_bytes())
        count = verify(interim)
        interim.replace(dest)
    print(f'{count:,} original samples verified in {dest.name}.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--source', type=Path, default=DEFAULT)
    parser.add_argument('--notes', type=Path)
    parser.add_argument('--replace', action='store_true')
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    if args.verify:
        print(f'{verify(args.destination):,} samples verified.')
    else:
        pack(args.source, args.destination, args.notes, args.replace)
