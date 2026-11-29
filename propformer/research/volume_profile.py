"""Causal fixed-range volume profile: build, value area, shape classification, thin zones."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

VA_FRAC = 0.70
DD_SEP_FRAC = 0.20     # double distribution: peaks at least this fraction of the bins apart
DD_VALLEY = 0.50       # ... and valley <= this fraction of the smaller peak
THIN_VOL = 0.25        # thin: bin volume < 25% of the mean bin volume
THIN_SPAN = 0.15       # ... over a run spanning >= 15% of the range


@dataclass
class Profile:
    edges: np.ndarray      # (n+1,)
    centers: np.ndarray    # (n,)
    vol: np.ndarray        # (n,)
    poc: float             # center of the max bin
    vah: float             # upper edge of the highest value-area bin
    val: float             # lower edge of the lowest value-area bin
    lo: float
    hi: float


@dataclass
class Shape:
    kind: str                       # "DD", "P", "b", "D"
    hvn1: float = np.nan            # upper peak price (DD only)
    hvn2: float = np.nan            # lower peak price (DD only)
    lvn: float = np.nan             # valley price (DD only)
    thin: list = field(default_factory=list)   # [(low_edge, high_edge), ...]


def build_profile(o, h, l, v, i0: int, i1: int, n_bins: int = 50):
    """Profile of bars [i0, i1) only. Returns None if the range is empty or degenerate."""
    if i1 <= i0:
        return None
    hh = np.asarray(h[i0:i1], float)
    ll = np.asarray(l[i0:i1], float)
    vv = np.asarray(v[i0:i1], float)
    lo, hi = float(ll.min()), float(hh.max())
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return None
    edges = np.linspace(lo, hi, n_bins + 1)
    w = (hi - lo) / n_bins
    ov = np.minimum(hh[:, None], edges[None, 1:]) - np.maximum(ll[:, None], edges[None, :-1])
    ov = np.clip(ov, 0.0, None)
    rng = hh - ll
    flat = rng <= 0
    share = np.zeros_like(ov)
    nz = ~flat
    share[nz] = ov[nz] / rng[nz, None]
    if flat.any():  # zero-range bar: all volume in its bin
        b = np.clip(((hh[flat] - lo) / w).astype(int), 0, n_bins - 1)
        share[np.flatnonzero(flat), b] = 1.0
    vol = (share * vv[:, None]).sum(0)
    centers = 0.5 * (edges[:-1] + edges[1:])
    p = int(np.argmax(vol))
    total = vol.sum()
    a = b = p
    acc = vol[p]
    while acc < VA_FRAC * total and (a > 0 or b < n_bins - 1):
        up = vol[b + 1] if b < n_bins - 1 else -1.0
        dn = vol[a - 1] if a > 0 else -1.0
        if up >= dn:
            b += 1
            acc += vol[b]
        else:
            a -= 1
            acc += vol[a]
    return Profile(edges, centers, vol, float(centers[p]), float(edges[b + 1]), float(edges[a]), lo, hi)


def _peaks(s: np.ndarray) -> list:
    pad = np.concatenate([[-1.0], s, [-1.0]])
    return [i for i in range(len(s)) if pad[i + 1] > pad[i] and pad[i + 1] >= pad[i + 2]]


def thin_zones(pr: Profile) -> list:
    n = len(pr.vol)
    mean = pr.vol.mean()
    thin = pr.vol < THIN_VOL * mean
    zones = []
    i = 0
    while i < n:
        if thin[i]:
            j = i
            while j + 1 < n and thin[j + 1]:
                j += 1
            if (j - i + 1) / n >= THIN_SPAN - 1e-12:
                zones.append((float(pr.edges[i]), float(pr.edges[j + 1])))
            i = j + 1
        else:
            i += 1
    return zones


def shape(pr: Profile) -> Shape:
    n = len(pr.vol)
    pad = np.concatenate([[pr.vol[0]], pr.vol, [pr.vol[-1]]])
    s = np.convolve(pad, np.ones(3) / 3.0, mode="valid")
    pk = _peaks(s)
    best = None
    sep_min = DD_SEP_FRAC * n
    for x in range(len(pk)):
        for y in range(x + 1, len(pk)):
            a, b = pk[x], pk[y]
            if b - a < sep_min - 1e-12:
                continue
            mn = a + int(np.argmin(s[a:b + 1]))
            if s[mn] <= DD_VALLEY * min(s[a], s[b]):
                score = s[a] + s[b]
                if best is None or score > best[0]:
                    best = (score, a, b, mn)
    zones = thin_zones(pr)
    if best is not None:
        _, a, b, mn = best
        return Shape("DD", hvn1=float(pr.centers[b]), hvn2=float(pr.centers[a]), lvn=float(pr.centers[mn]), thin=zones)
    p = (pr.poc - pr.lo) / (pr.hi - pr.lo)
    kind = "P" if p >= 2 / 3 else ("b" if p <= 1 / 3 else "D")
    return Shape(kind, thin=zones)
