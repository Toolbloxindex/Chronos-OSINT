"""Rank every whole-second start by Pearson correlation. All reference values are in mHz."""
import numpy as np
from datetime import timedelta
from scipy import signal


def windows(r, bad, width):
    def moving(x):
        cs = np.r_[0., np.cumsum(x, dtype=np.float64)]
        return cs[width:]-cs[:-width]
    # Require at least 0.5 mHz of local variation. Exclude constant outages
    # and samples close to flagged readings before dividing by the deviation.
    energy = moving(r*r) - moving(r)**2/width
    valid = energy > width*0.25
    if np.any(bad): valid &= moving(bad)==0
    inv = np.zeros_like(energy)
    inv[valid] = 1/np.sqrt(energy[valid])
    return inv


def unit(q):
    x = np.asarray(q, dtype=float)
    x = x - x.mean()
    d = np.linalg.norm(x)
    if not np.isfinite(d) or d < 1e-11:
        raise ValueError("Flat or invalid query")
    return x/d


def peaks(q, r, inv, k=2, spacing=30):
    x = unit(q).astype(r.dtype)
    scores = signal.oaconvolve(r, x[::-1], mode='valid') * inv
    scores[inv==0] = -np.inf
    for _ in range(k):
        i = int(np.argmax(scores))
        if not np.isfinite(scores[i]):
            break
        yield i, float(np.clip(scores[i],-1,1))
        scores[max(0,i-spacing):i+spacing+1] = -np.inf


def search(queries, chunks, skip=3, progress=False):
    """Only numeric queries and reference segments enter the search, never file labels."""
    result = {key: [] for key in queries}
    units = {key: 0 for key in queries}
    for clock, r, bad in chunks:
        if callable(progress):
            progress(clock)
        elif progress and clock.month == 1:
            print("Searching", clock.year, flush=True)
        for width in sorted({len(q) for q in queries.values()}):
            if len(r) < width:
                continue
            inv = windows(r, bad, width)
            count = int((inv>0).sum())
            if not count:
                continue
            for key, q in queries.items():
                if len(q)!=width:
                    continue
                units[key]+=count
                for pos,score in peaks(q,r,inv):
                    when = clock + timedelta(seconds=pos-skip)
                    result[key].append((score, when, r[pos:pos+width].copy(), clock))
    return {key: (sorted(rows, key=lambda a:a[0], reverse=True), units[key])
            for key,rows in result.items()}
