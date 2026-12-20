"""Build the two offline examples. Ground truth stays outside the matcher."""
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from bank import blocks, parse_day, utc

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'examples'


def camera():
    # 16x8 light tiles from a CC BY 4.0 recording, no sound or original frames.
    # Fernández-Menduiña & Pérez-González, DOI 10.5281/zenodo.3549379
    with np.load(ROOT/'research/measurements/mov2.npz', allow_pickle=False) as data:
        t = data['t']
        keep = (t >= 0) & (t < 120)
        frames = data['a'][keep]
        tiles = frames.reshape(len(frames), 16, 4, 8, 4).mean((2, 4))
        np.savez_compressed(OUT/'room.npz', a=np.rint(tiles).astype('<u2'), t=t[keep])


def audio():
    # Illustrative generated 200 Hz tone using real GB variation and slight drift.
    at = parse_day('2025-03-08')+13*3600+15*60+12
    block = next(blocks('gb', begin=at, end=at+24))
    raw = block.load()[at-block.start:at-block.start+24].astype('d')
    assert len(raw) == 24 and (abs(raw) < 500).all()
    fs = 16000
    t = np.arange(24*fs)/fs
    freq = 50 + (np.interp(t, np.arange(24)+.5, raw)+1.2)/1000
    phase = np.cumsum(freq)*2*np.pi/fs
    x = .04*np.sin(4*phase)+.014*np.cos(2*phase)
    rng = np.random.default_rng(42)
    x += rng.normal(0, .002, len(t))
    wavfile.write(OUT/'tone.wav', fs, np.rint(32768*x).astype('<i2'))
    print('Synthetic signal', utc(at))


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    camera()
    audio()
