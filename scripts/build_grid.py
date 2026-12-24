"""Build a verified local Chronos volume from Open-ENF releases or the Acoculco sample."""
import argparse
import hashlib
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
import archive
import bank
import bundle


# Identify the exact public releases used during evaluation. File names vary
# across mirrors and the German file includes samples past its documented end.
EXPECTED = {
    "gb": "8dca0c017e70050e3f6e5606fdab19fbf2846d35dfa83424224ace4000d2144b",
    "de": "74e3bfa10fd22ae2792a114378f121f010c538e29524747d1a10b622f7de3e9f",
}


def build(destination, databases, *, mx=False):
    if destination.suffix != ".grid":
        raise ValueError("Choose a destination ending in .grid.")
    if destination.exists() or destination.is_symlink():
        raise ValueError(f"{destination} already exists. Choose a new output file.")
    sources = {}
    for grid, path in databases.items():
        path = path.expanduser().resolve(strict=True)
        with path.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        if digest != EXPECTED[grid]:
            raise ValueError(f"Unrecognized {grid.upper()} release. Check the source and "
                             "download the complete, uncompressed .freqdb listed in docs/reference.md.")
        sources[grid] = path

    destination.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        folder = Path(tmp)
        for grid, path in sources.items():
            (folder / archive.NAMES[grid]).symlink_to(path)
        # Keep the examples usable without adding duplicate observations
        # to a month already covered by one of the source databases.
        sample = ROOT / "examples" / "mini.grid"
        bundle.verify(sample)
        for grid in archive.EUROPE:
            for block in bank.blocks(grid, sample):
                month = bank.utc(block.start).strftime("%Y-%m")
                if grid in sources and (grid == "de" or (grid == "gb" and month == "2018-03")):
                    continue
                (folder / grid).mkdir(exist_ok=True)
                np.savez(folder / grid / f"{month}.npz", y=block.load())
        if mx:
            (folder / "mx").mkdir()
            (folder / "mx" / "2018-05.npz").symlink_to((ROOT / "examples" / "acoculco.npz").resolve(strict=True))
        # Pack into a private directory. Only expose a fully verified volume,
        # and fail if another builder created the destination in the meantime.
        finished = folder / "assembled.grid"
        bundle.pack(folder, finished, notes=ROOT / "SOURCES.md")
        destination.hardlink_to(finished)
    print(f"Ready. Run ./chronos start --data \"{destination}\" after stopping any older instance.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gb", type=Path, help="British Open-ENF .freqdb, 2014–2021")
    parser.add_argument("--de", type=Path, help="Continental European Open-ENF .freqdb, 2010–2020")
    parser.add_argument("--mx", action="store_true", help="Include the experimental Acoculco sample (May 2018)")
    parser.add_argument("-o", "--output", type=Path, default=ROOT / "data" / "Chronos.grid")
    args = parser.parse_args()
    inputs = {grid: getattr(args, grid) for grid in EXPECTED if getattr(args, grid)}
    if not inputs and not args.mx:
        parser.error("Supply --gb, --de or --mx. See docs/reference.md.")
    try:
        build(args.output.expanduser(), inputs, mx=args.mx)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
