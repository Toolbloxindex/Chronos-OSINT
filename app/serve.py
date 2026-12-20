"""Loopback-only HTTP service for Chronos. No account, telemetry or cloud calls."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import socket
import sys
import tempfile
import threading
import time
from urllib.parse import urlsplit
import webbrowser

from archive import DEFAULT
from bank import catalog
from bundle import volume, open_volume
from capture import Cancelled
from grids import DATA
from instrument import analyze, parse_options, BASE, VERSION
from rolling import library

STATIC = BASE/'web'
ROOT = BASE/'.uploads'
TOKEN = secrets.token_urlsafe(32)
JOB_PATH = re.compile(r'^/api/jobs/([a-f0-9]{32})$')
MAX_SIZE = 2*1024**3
MAX_LOGICAL = 128*1024**3
RESERVE = 2_500_000_000


def sparse_storage():
    """Only enable excerpt mode where holes occupy no physical storage."""
    if os.name != 'posix':
        return False
    try:
        with tempfile.TemporaryFile(dir=ROOT) as f:
            f.seek(2*1024**2)
            f.write(b'0')
            f.flush()
            return os.fstat(f.fileno()).st_blocks * 512 < 256*1024
    except (OSError, AttributeError):
        return False


def layout(ranges, length, sparse):
    """Validate ordered, disjoint slices against physical and logical caps."""
    if ranges is None:
        return [(0, length)]
    if not sparse or type(ranges) is not list or not 2 <= len(ranges) <= 16:
        raise ValueError('Invalid slice table')
    total, previous = 0, -1
    for pair in ranges:
        if type(pair) is not list or len(pair) != 2 or any(type(x) is not int for x in pair):
            raise ValueError('Invalid slice bounds')
        a, b = pair
        if not previous < a < b <= MAX_LOGICAL:
            raise ValueError('Invalid slice range')
        total += b-a
        previous = b
    if ranges[0][0] != 0 or ranges[0][1] < 16 or total != length:
        raise ValueError('Invalid slice size')
    return ranges


def size_limit():
    return max(0, min(MAX_SIZE, shutil.disk_usage(BASE).free-RESERVE))


@dataclass
class Job:
    name: str
    event: threading.Event = field(default_factory=threading.Event)
    phase: str = 'upload'
    message: str = 'Reading file'
    share: float = 0.
    done: float = 0.
    result: dict | None = None

    def advance(self, share, message):
        with state.lock:
            self.phase, self.share, self.message = 'working', share, message

    def finish(self, phase, message, result=None):
        with state.lock:
            self.phase, self.done, self.message = phase, time.monotonic(), message
            self.result = result
            if state.busy is self:
                state.busy = None

    def snapshot(self):
        return dict(state=self.phase, message=self.message, share=self.share, result=self.result)


class Service:
    def __init__(self):
        self.lock = threading.RLock()
        self.busy = None
        self.jobs = {}
        self.data = DEFAULT
        self.sparse = False

    def expire(self):
        with self.lock:
            now = time.monotonic()
            for name, job in list(self.jobs.items()):
                if job.done and (now-job.done > 1800 or len(self.jobs) > 12):
                    del self.jobs[name]

    def assign(self, name):
        with self.lock:
            self.expire()
            if self.busy is not None or name in self.jobs:
                return None
            self.busy = self.jobs[name] = Job(name)
            return self.busy

    def stop(self):
        with self.lock:
            if self.busy:
                self.busy.event.set()

    def coverage(self):
        if (path := volume(self.data)) is not None:
            return open_volume(path).coverage
        src = (DATA if self.data == DEFAULT else self.data)/'coverage.json'
        if src.is_file():
            return json.loads(src.read_text())
        return catalog(self.data)


state = Service()


def process(job, tmp, path, other, options, demo):
    result = None
    try:
        job.advance(.005, 'Opening the recording')
        result = analyze(path, options, root=state.data, companion=other, demo=demo,
                         cancel=job.event, progress=job.advance, decoded=tmp.close)
        # Serialization is checked before marking completion.
        json.dumps(result, allow_nan=False)
        phase, message = 'done', 'Analysis complete'
    except Cancelled:
        phase, message = 'cancelled', 'Analysis cancelled'
    except FileNotFoundError:
        phase, message = 'error', 'A decoder or local reference file is missing. Check the installation.'
    except ValueError as exc:
        phase, message = 'error', str(exc)[:280]
    except (MemoryError, OSError):
        phase, message = 'error', 'The Mac ran out of resources. Try a shorter recording or excerpt.'
    except Exception as exc:
        # Never log media, paths, or metadata. Only the exception class is useful here.
        print('Analysis error', type(exc).__name__, file=sys.stderr, flush=True)
        phase, message = 'error', 'Could not finish this reading. Try a different excerpt or signal.'
    finally:
        try:
            tmp.close()
        except OSError:
            phase, message = 'error', 'Unable to remove the temporary copy. Check local disk access.'
    if job.event.is_set() and phase != 'error':
        phase, message = 'cancelled', 'Analysis cancelled'
    job.finish(phase, message, result if phase == 'done' else None)


class Site(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 24
    active_file = None

    def service_actions(self):
        state.expire()
        if self.active_file is not None and not self.active_file.is_file():
            raise KeyboardInterrupt

    def handle_error(self, request, client_address):
        # A browser can leave mid-transfer. No request URLs or paths in logs.
        pass


class Handler(BaseHTTPRequestHandler):
    server_version = 'Chronos'
    sys_version = ''

    def setup(self):
        super().setup()
        self.connection.settimeout(45)

    def log_message(self, fmt, *args):
        return

    def send_data(self, status, data, mime='application/json; charset=utf-8'):
        if not isinstance(data, bytes):
            data = json.dumps(data, allow_nan=False, separators=(',', ':')).encode()
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('X-Frame-Options', 'DENY')
        self.send_header('Referrer-Policy', 'no-referrer')
        self.send_header('Cross-Origin-Resource-Policy', 'same-origin')
        self.send_header('Permissions-Policy', 'camera=(), microphone=(), geolocation=()')
        self.send_header('Content-Security-Policy',
                         "default-src 'self'; connect-src 'self'; object-src 'none'; "
                         "frame-ancestors 'none'; base-uri 'none'; form-action 'none'; "
                         "style-src 'self' 'unsafe-inline'; img-src 'self' blob: data:; media-src 'self' blob:")
        self.end_headers()
        if self.command != 'HEAD':
            self.wfile.write(data)

    def error(self, code, message):
        self.close_connection = True
        self.send_data(code, {'error': message})

    def safe(self, private=False):
        port = self.server.server_port
        hosts = [f'localhost:{port}', f'127.0.0.1:{port}']
        host = self.headers.get('Host', '')
        origin = self.headers.get('Origin')
        # A click from a local guide or another site may open the landing
        # page. Cross-site requests to the API stay blocked in every mode.
        navigating = (not private and self.command == 'GET' and urlsplit(self.path).path in ('/', '/benchmarks')
                      and self.headers.get('Sec-Fetch-Mode') == 'navigate'
                      and self.headers.get('Sec-Fetch-Dest') == 'document')
        if (host not in hosts or (origin is not None and origin != 'http://'+host)
                or (not navigating and self.headers.get('Sec-Fetch-Site', 'none') not in ('same-origin', 'none'))
                or (private and self.headers.get('X-Chronos', '') != TOKEN)):
            self.error(403, 'Use the local Chronos tab.')
            return False
        return True

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        path = urlsplit(self.path).path
        if not self.safe(path.startswith('/api/') and path != '/api/health'):
            return
        if path == '/api/health':
            info = dict(app='Chronos', version=VERSION)
            if self.server.active_file is not None:
                info['instance'] = self.server.active_file.name
            self.send_data(200, info)
            return
        if path == '/api/config':
            self.send_data(200, dict(version=VERSION, max_bytes=size_limit(), sparse=state.sparse, native=bool(library()),
                                     practice=Path(state.data).name=='mini.grid',
                                     benchmarks=all((STATIC/('benchmarks.'+suffix)).is_file()
                                                    for suffix in ('json','csv','html','css','js')),
                                     coverage=state.coverage()))
            return
        if match := JOB_PATH.fullmatch(path):
            with state.lock:
                job = state.jobs.get(match[1])
                snapshot = job.snapshot() if job else None
            if snapshot is None:
                self.error(404, 'This reading expired. Run the search again.')
            else:
                self.send_data(200, snapshot)
            return
        if path == '/':
            doc = (STATIC/'index.html').read_text().replace('__LOCAL_TOKEN__', TOKEN)
            self.send_data(200, doc.encode(), 'text/html; charset=utf-8')
            return
        if path in ('/examples/tone.wav', '/examples/pub.wav', '/examples/vigo.mp4', '/examples/vigo.png'):
            mime = {'.mp4':'video/mp4', '.png':'image/png', '.wav':'audio/wav'}[Path(path).suffix]
            self.send_data(200, (BASE/path[1:]).read_bytes(), mime)
            return
        if path == '/sources':
            self.send_data(200, (BASE/'SOURCES.md').read_bytes(), 'text/plain; charset=utf-8')
            return
        if path == '/benchmarks':
            self.send_data(200, (STATIC/'benchmarks.html').read_bytes(), 'text/html; charset=utf-8')
            return
        if path in ('/app.js', '/draw.js', '/report.js', '/excerpt.js', '/style.css', '/mark.svg', '/fonts/plex.ttf', '/fonts/manrope.ttf',
                    '/benchmarks.css', '/benchmarks.js', '/benchmarks.json', '/benchmarks.csv',
                    '/fonts/manrope-OFL.txt', '/fonts/ibmplexmono-OFL.txt'):
            mime = {'.js':'text/javascript', '.ttf':'font/ttf'}.get(Path(path).suffix)
            asset = STATIC/path[1:]
            if not asset.is_file():
                self.error(404, 'No such resource.')
                return
            self.send_data(200, asset.read_bytes(), mime or mimetypes.guess_type(path)[0])
            return
        self.error(404, 'No such resource.')

    def do_DELETE(self):
        if not self.safe(True):
            return
        match = JOB_PATH.fullmatch(self.path)
        if not match:
            self.error(404, 'No such resource.')
            return
        with state.lock:
            job = state.jobs.get(match[1])
            if job and not job.done:
                job.event.set()
            elif job:
                del state.jobs[match[1]]
        self.send_data(200, dict(ok=True))

    def receive(self, job, stack, ranges):
        # On POSIX no persistent filename is needed, even during upload.
        # Kernel descriptors close automatically if a process crashes.
        if os.name == 'posix':
            out = stack.enter_context(tempfile.TemporaryFile(dir=ROOT))
        else:
            folder = stack.enter_context(tempfile.TemporaryDirectory(prefix='reading-', dir=ROOT))
            out = (Path(folder)/'input.media').open('xb')
        remaining = sum(b-a for a,b in ranges)
        try:
            for a,b in ranges:
                out.seek(a)
                while a<b:
                    if job.event.is_set():
                        raise Cancelled()
                    if remaining > size_limit():
                        raise ValueError('Too little free disk space. Choose a smaller excerpt.')
                    data = self.rfile.read(min(1024**2, b-a))
                    if not data:
                        raise Cancelled()
                    out.write(data)
                    a += len(data)
                    remaining -= len(data)
            out.flush()
        finally:
            if os.name != 'posix':
                out.close()
        return out if os.name == 'posix' else Path(out.name)

    def do_POST(self):
        if not self.safe(True):
            return
        match = JOB_PATH.fullmatch(self.path)
        if not match:
            self.error(404, 'No such resource.')
            return
        if self.headers.get('Transfer-Encoding') or len(self.headers.get_all('Content-Length', [])) != 1:
            self.error(411, 'A complete file with a known size is required.')
            return
        try:
            length = int(self.headers['Content-Length'])
            if length < 0 or length > size_limit():
                self.error(413, 'File too large for the available local space. Use a smaller excerpt.')
                return
            raw = self.headers.get('X-Options', '{}')
            if len(raw) > 2048:
                raise ValueError('Too many options.')
            request = json.loads(raw)
            options = parse_options(request)
            companion_bytes = request.get('companion_bytes', 0)
            demo = request.get('demo')
            if (type(companion_bytes) is not int or companion_bytes < 0
                    or (companion_bytes and companion_bytes >= length)):
                raise ValueError('Invalid companion file.')
            if demo not in (None, 'film', 'pub', 'room', 'tone') or bool(demo) != (length == 0):
                raise ValueError('Choose a recording or a sample.')
            main_ranges = layout(request.get('ranges'), length-companion_bytes, state.sparse)
            other_ranges = layout(request.get('companion_ranges'), companion_bytes, state.sparse)
        except (ValueError, TypeError, json.JSONDecodeError):
            self.error(400, 'Check the file, date range and excerpt settings.')
            return
        job = state.assign(match[1])
        if not job:
            self.error(409, 'Another analysis is running on this Mac. Finish or cancel it first.')
            return
        tmp = None
        path = other = None
        try:
            tmp = ExitStack()
            if not demo:
                path = self.receive(job, tmp, main_ranges)
                if companion_bytes:
                    other = self.receive(job, tmp, other_ranges)
            worker = threading.Thread(target=process, args=(job, tmp, path, other, options, demo),
                                      name='chronos-analysis', daemon=False)
            worker.start()
        except (Cancelled, socket.timeout, OSError, ValueError, RuntimeError) as exc:
            if tmp is not None:
                tmp.close()
            job.finish('cancelled', 'Upload stopped')
            self.error(400, str(exc) if isinstance(exc, ValueError) else 'File transfer interrupted.')
            return
        self.send_data(202, dict(accepted=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8787)
    parser.add_argument('--open', action='store_true', help='Open a browser tab')
    parser.add_argument('--managed', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--data', type=Path, default=DEFAULT)
    args = parser.parse_args()
    state.data = args.data.resolve()
    ROOT.mkdir(mode=0o700, exist_ok=True)
    if ROOT.is_symlink() or ROOT.stat().st_mode & 0o077:
        raise SystemExit('The private upload folder must be accessible only to its owner.')
    state.sparse = sparse_storage()
    server = Site(('127.0.0.1', args.port), Handler)
    if args.managed:
        # The launcher can close only its own server, via the local file
        # system. There is no shutdown API or process ID to reuse.
        folder = BASE/'.run'
        folder.mkdir(mode=0o700, exist_ok=True)
        if folder.is_symlink() or folder.stat().st_mode & 0o077:
            raise SystemExit('Only the current user should have access to .run.')
        server.active_file = folder / secrets.token_hex(24)
        server.active_file.touch(mode=0o600, exist_ok=False)
    url = f'http://127.0.0.1:{server.server_port}/'
    print('Chronos is ready at', url, flush=True)
    if args.open:
        webbrowser.open(url)

    def stop(*args):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    try:
        server.serve_forever(poll_interval=.35)
    except KeyboardInterrupt:
        pass
    finally:
        state.stop()
        server.server_close()
        if server.active_file is not None:
            server.active_file.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
