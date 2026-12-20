"""Start, verify or stop this copy of the private Chronos website."""
from __future__ import annotations

import argparse
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import webbrowser

BASE = Path(__file__).resolve().parents[1]
RUN = BASE / '.run'
HOST = '127.0.0.1'


def server(port):
    """Distinguish our instance, another listener, and an unused port."""
    con = http.client.HTTPConnection(HOST, port, timeout=1.5)
    try:
        try:
            con.connect()
        except ConnectionRefusedError:
            return None
        con.request('GET', '/api/health')
        response = con.getresponse()
        health = json.loads(response.read(4096))
        if response.status == 200 and health.get('app') == 'Chronos':
            code = health.get('instance')
            if isinstance(code, str) and re.fullmatch('[a-f0-9]{48}', code):
                flag = RUN / code
                if not RUN.is_symlink() and flag.is_file() and not flag.is_symlink():
                    return flag
    except (OSError, ValueError, AttributeError, http.client.HTTPException):
        pass
    finally:
        con.close()
    raise SystemExit(f'Port {port} is already occupied. Use ./chronos start --port {port+1}.')


def check(data, verbose=False):
    for binary in ('ffmpeg', 'ffprobe'):
        if not shutil.which(binary):
            raise SystemExit(f'{binary} is missing. Install FFmpeg and run ./chronos check again.')
    try:
        import numpy
        import scipy
        import apple
        import accelerator
        import rolling
        import instrument
        import bundle
        import archive
        import bank
        from capture import supports_fd
    except ImportError as exc:
        raise SystemExit('Python dependencies unavailable. Run ./setup.sh in the Chronos folder.\n'+str(exc)) from None
    root = data or archive.DEFAULT
    try:
        book = bundle.volume(root)
        if book:
            available = bundle.open_volume(book).coverage
        else:
            available = [k for k in archive.GRIDS if next(bank.blocks(k, root), None)]
    except (KeyError, OSError, ValueError, bundle.BadZipFile):
        raise SystemExit('Could not read the local reference volume. Check Chronos.grid.') from None
    if not available:
        raise SystemExit('No reference measurements found. Place Chronos.grid in the data folder.')
    for file in ('web/index.html', 'web/app.js', 'models/aperture.npz', 'models/bands.npz',
                 'models/transfer.npz', 'models/acoustic.npz', 'models/motion.npz',
                 'examples/tone.wav', 'examples/room.npz'):
        if not (BASE/file).is_file():
            raise SystemExit(f'Missing {file}. Restore the complete Chronos folder.')
    if verbose:
        print(f'Chronos {instrument.VERSION} · {sys.platform} · Python {sys.version.split()[0]}')
        print(f'NumPy {numpy.__version__} · SciPy {scipy.__version__}')
        cpu = 'native CPU' if rolling.library() else 'NumPy fallback'
        print('Search engine', ('Metal and ' if accelerator.available() else '')+cpu)
        print('Video decoder', 'AVFoundation and FFmpeg' if apple.available() and not os.environ.get('CHRONOS_SOFTWARE') else 'FFmpeg')
        print('FFmpeg and ffprobe ready', '(anonymous file descriptors)' if supports_fd() else '')
        print('Source', 'portable volume' if book else 'working archives')
        print('Available grids', ', '.join(available))
        if shutil.disk_usage(BASE).free < 2_500_000_000:
            print('Low storage. Free disk space before uploading files.')


def local_volume():
    """The launcher can live alongside the data or one folder below it."""
    override = os.environ.get('CHRONOS_GRID')
    if override:
        return Path(override).expanduser().resolve()
    for folder in (BASE/'data', BASE, BASE.parent):
        path = folder / 'Chronos.grid'
        if path.is_file():
            return path
    # A clean checkout is immediately usable for the two worked examples.
    # Never mask an existing set of unpacked working references.
    sample = BASE/'examples'/'mini.grid'
    if sample.is_file() and not any((BASE/'data').glob('*/*.npz')):
        from archive import NAMES, DEFAULT
        if not any((folder/f).is_file() for folder in (BASE/'data',DEFAULT) for f in NAMES.values()):
            return sample
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['start', 'stop', 'status', 'check'])
    parser.add_argument('--port', type=int, default=8787)
    parser.add_argument('--data', type=Path, help='Directory or .grid file for a new instance')
    parser.add_argument('--no-open', action='store_true', help='Leave the browser unchanged')
    args = parser.parse_args()
    if not 1024 <= args.port <= 65534:
        parser.error('Choose a local port in the range 1024–65534.')
    if args.data:
        args.data = args.data.expanduser().resolve()
        if not args.data.exists():
            parser.error('Missing reference file or folder.')
    if args.action == 'check':
        check(args.data or local_volume(), True)
        return
    url = f'http://{HOST}:{args.port}/'
    flag = server(args.port)
    if args.action == 'status':
        print(url if flag else 'Chronos is stopped.')
        return
    if args.action == 'stop':
        if flag:
            flag.unlink(missing_ok=True)
            until = time.monotonic()+6
            while time.monotonic() < until:
                time.sleep(.15)
                try:
                    if server(args.port) is None:
                        break
                except SystemExit:
                    # The server may be finishing its current poll.
                    pass
            else:
                raise SystemExit('Stop requested. Chronos is finishing its current read.')
        print('Chronos is stopped.')
        return
    if flag is None:
        data = args.data or local_volume()
        check(data)
        cmd = [sys.executable, '-Bs', str(BASE/'app/serve.py'), '--managed', '--port', str(args.port)]
        if data:
            cmd += ['--data', str(data)]
        with open(os.devnull, 'r+b') as null:
            child = subprocess.Popen(cmd, cwd=BASE, start_new_session=True, close_fds=True,
                                     stdin=null, stdout=null, stderr=null)
        until = time.monotonic()+40
        while time.monotonic() < until:
            time.sleep(.1)
            if server(args.port):
                break
            if child.poll() is not None:
                raise SystemExit('Startup failed. Run ./chronos serve for details.')
        else:
            child.terminate()
            raise SystemExit('Startup timed out. Run ./chronos serve for details.')
    elif args.data:
        raise SystemExit('Stop Chronos before switching databases with --data.')
    print(url)
    if not args.no_open:
        webbrowser.open(url)


if __name__ == '__main__':
    main()
