#!/bin/sh
# Optional installation for a fresh machine. Does not change system Python.
set -eu
BASE="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)"
cd "$BASE"
unset PYTHONHOME PYTHONPATH
PATH="$PATH:/opt/homebrew/bin:/usr/local/bin"
export PATH
for dep in python3 ffmpeg ffprobe; do
    command -v "$dep" >/dev/null || { echo "Missing $dep. See README.md." >&2; exit 1; }
done
python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3,11) else 1)' || {
    echo 'Use Python 3.11 or newer.' >&2; exit 1; }
if [ ! -x .venv/bin/python ]; then python3 -m venv .venv; fi
.venv/bin/python -m pip install --only-binary=:all: -r app/requirements.txt
.venv/bin/python app/rolling.py --build || echo "Native build unavailable. The NumPy fallback will be slower."
.venv/bin/python app/accelerator.py --build || echo "Optional Metal search unavailable. Using the CPU."
.venv/bin/python app/apple.py --build || echo "Optional macOS movie helper unavailable. Using FFmpeg."
./chronos check
