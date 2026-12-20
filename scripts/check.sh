#!/bin/sh
# Local release checks. No external reference archive or cloud service required.
set -eu
cd "$(dirname "$0")/.."
if [ ! -x .venv/bin/python ]; then
    echo "Run ./setup.sh first." >&2
    exit 1
fi
export PYTHONPATH="$PWD/app" PYTHONDONTWRITEBYTECODE=1
unset PYTHONHOME CHRONOS_GRID
./chronos verify examples/mini.grid
.venv/bin/python - <<'PY'
import json
import subprocess

checks = {
    "film": "2015-07-14T08:42:17Z", "pub": "2018-03-12T12:48:53Z",
    "tone": "2025-03-08T13:15:12Z", "room": "2019-05-08T18:05:05Z",
}
for name, expected in checks.items():
    command = ["./chronos", "--data", "examples/mini.grid", "--example", name, "--json"]
    result = json.loads(subprocess.check_output(command))["decision"]
    if result["verdict"] != "candidate" or result.get("candidate_start_utc") != expected:
        raise SystemExit(f"{name} failed. Expected {expected}, received {result}")
    print(f"{name} matched {expected}", flush=True)
PY
.venv/bin/python -m unittest discover -s tests
.venv/bin/python -m unittest discover -s app
if command -v node >/dev/null; then
    for script in web/*.js; do node --check "$script"; done
else
    echo "Node.js is unavailable. Skipped JavaScript syntax checks."
fi
