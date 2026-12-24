"""Console entrypoint for the pipx/PyPI chronos-osint package."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys


def _bundle_root() -> Path:
    bundled = Path(__file__).resolve().parent / "_bundle"
    if (bundled / "app" / "launch.py").is_file():
        return bundled
    return Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        args = ["start"]
    root = _bundle_root()
    cmd = args[0]
    if cmd in ("start", "stop", "status", "check"):
        script = root / "app" / "launch.py"
        rest = args
    elif cmd == "serve":
        script = root / "app" / "serve.py"
        rest = args[1:]
    elif cmd == "verify":
        script = root / "app" / "bundle.py"
        rest = ["--verify", *args[1:]]
    elif cmd == "build-grid":
        script = root / "scripts" / "build_grid.py"
        rest = args[1:]
    else:
        script = root / "app" / "chronos.py"
        rest = args

    env = os.environ.copy()
    env.pop("PYTHONHOME", None)
    app_dir = str(root / "app")
    prev = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{app_dir}{os.pathsep}{prev}" if prev else app_dir
    return subprocess.call([sys.executable, "-Bs", str(script), *rest], env=env)


if __name__ == "__main__":
    raise SystemExit(main())
