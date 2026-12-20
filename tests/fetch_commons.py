"""Reproduce the nine public Wikimedia evaluation observations.

Original public sources are streamed one at a time into temporary files.
Check both size and SHA-256 against the version used in the experiments.
Wikimedia may regenerate its Polish 480p derivative in the future.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import urllib.parse

import collect

SOURCES = json.loads(Path(__file__).with_name('commons.json').read_text())


def fetch(key, folder):
    item = SOURCES[key]
    folder.mkdir(exist_ok=True, parents=True)
    if collect.current(folder/(key + '.npz')):
        return False
    if shutil.disk_usage(folder).free < item['bytes'] + 2_500_000_000:
        raise OSError('More free space is required for decoding.')
    url = urllib.parse.urlsplit(item['url'])
    if url.scheme != 'https' or url.hostname != 'upload.wikimedia.org':
        raise ValueError('Expected a Wikimedia CDN URL.')
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        path = Path(temp)/(key + Path(url.path).suffix)
        subprocess.run(['curl', '--fail', '--location', '--proto', '=https',
                        '--max-filesize', str(item['bytes']), '--max-time', '900',
                        '--user-agent', 'ChronosENF/2.0 (published ENF research media)',
                        '-o', str(path), item['url']], check=True)
        with path.open('rb') as src:
            if path.stat().st_size != item['bytes'] or \
                    hashlib.file_digest(src, 'sha256').hexdigest() != item['sha256']:
                raise ValueError(f'The published media has changed for {key}.')
        collect.collect(path, key, 480, folder)
    return True


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, default=Path('research/measurements'))
    parser.add_argument('ids', nargs='*')
    args = parser.parse_args()
    for key in args.ids or SOURCES:
        if fetch(key, args.folder):
            time.sleep(4)
