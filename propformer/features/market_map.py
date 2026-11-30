"""Market map: per (bar, asset) price-axis picture of volume profiles and swing structure.

At main bar ``t`` each asset gets ``bins`` price slots spanning ``close_t +/- span_atr * ATR_t``.
Channels: rolling volume profiles (``vp_<w>``), time-at-price (``tpo_<w>``) and swing-structure
levels (``res_unbroken``, ``sup_unbroken``, ``flip_support``, ``flip_resistance``).
Everything is strictly causal: only main bars <= t and fine bars closed by the close of main bar t.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from ..config import Config, MapConfig
from ..research.structure import find_swings
from ..types import MarketPanel
from ..utils import get_logger, timeframe_to_timedelta
from .engineering import compute_atr

log = get_logger(__name__)

STRUCT_CHANNELS = ["res_unbroken", "sup_unbroken", "flip_support", "flip_resistance"]
FINE_MAX_WINDOW_NS = int(pd.Timedelta(days=7).value)
LAYER_CLIP = 3.0
FORECAST_FIELDS = {"forecast", "forecast_weight", "importance", "forecast_calibrate", "forecast_kind"}  # not part of the input map (cache key)


def map_channel_names(mcfg: MapConfig) -> list[str]:
    names = [f"vp_{w}" for w in mcfg.windows]
    if mcfg.tpo_window:
        names.append(f"tpo_{mcfg.tpo_window}")
    return names + list(STRUCT_CHANNELS)


def _ns(idx: pd.DatetimeIndex) -> np.ndarray:
    return idx.as_unit("ns").asi8


def bin_offsets_atr(mcfg: MapConfig) -> np.ndarray:
    """ATR offset of every bin centre from the close: bins evenly span close +/- span_atr x ATR."""
    n = mcfg.bins
    return ((np.arange(n) + 0.5) / n * 2.0 - 1.0) * mcfg.span_atr


def bin_edges_atr(mcfg: MapConfig) -> np.ndarray:
    """(bins + 1,) bin edges in ATR units around the close (the first/last are -/+ span_atr)."""
    return np.linspace(-mcfg.span_atr, mcfg.span_atr, mcfg.bins + 1)


def atr_and_computable(panel: MarketPanel, atr_period: int) -> tuple[np.ndarray, np.ndarray]:
    """``(atr, comp)``: the ATR used as the map's price unit at every (bar, asset) and the cells where
    a map (centre = close_t, unit = ATR_t) can be built. Shared by the input map and the forecast targets."""
    atr = compute_atr(panel, atr_period)
    return atr, np.isfinite(atr) & (atr > 0) & np.isfinite(panel.close)


# --------------------------------------------------------------------------- volume profile layers
class _Source:
    """Bars of one timeframe, cleaned for profile computation (NaN bars get zero weight)."""

    def __init__(self, p: MarketPanel):
        self.idx_ns = _ns(p.index)
        self.delta_ns = int(p.bar_delta.value)
        ok = p.valid() & np.isfinite(p.volume)
        self.ok = np.ascontiguousarray(ok.T.astype(np.float32))  # (A, T)
        self.low = np.ascontiguousarray(np.where(ok, p.low, 0.0).T)
        self.high = np.ascontiguousarray(np.where(ok, p.high, 0.0).T)
        self.vol = np.ascontiguousarray(np.where(ok, p.volume, 0.0).T.astype(np.float32))
        self.zr = np.ascontiguousarray((self.high <= self.low).astype(np.float64))


def _window_bounds(src: _Source, ct_ns: np.ndarray, w_ns: int) -> tuple[np.ndarray, np.ndarray]:
    """[lo, hi) of source bars whose close time is in (ct - w, ct]."""
    hi = np.searchsorted(src.idx_ns, ct_ns - src.delta_ns, side="right")
    lo = np.searchsorted(src.idx_ns, ct_ns - w_ns - src.delta_ns, side="right")
    return lo, hi


def _profiles(src: _Source, a: int, c: float, atr: float, los: list[int], use_vol: list[bool], hi: int,
              edges_in: np.ndarray, bins: int) -> np.ndarray:
    """(n_windows, bins) rows of log1p(bins * share) for windows [los[i], hi) of source asset ``a``."""
    nw = len(los)
    lo_min = min(los)
    n = hi - lo_min
    if n <= 0:
        return np.zeros((nw, bins), np.float32)
    inv_atr = 1.0 / atr
    l = (src.low[a, lo_min:hi] - c) * inv_atr + 1e-6 * src.zr[a, lo_min:hi]
    h = (src.high[a, lo_min:hi] - c) * inv_atr
    invr = (1.0 / np.maximum(h - l, 1e-6)).astype(np.float32)
    frac = (edges_in[None, :] - l.astype(np.float32)[:, None]) * invr[:, None]
    np.clip(frac, 0.0, 1.0, out=frac)
    W = np.zeros((nw, n), np.float32)
    for i in range(nw):
        o = los[i] - lo_min
        W[i, o:] = src.vol[a, los[i]:hi] if use_vol[i] else src.ok[a, los[i]:hi]
    S = W @ frac  # mass below each interior edge
    tot = W.sum(1)
    cum = np.concatenate([np.zeros((nw, 1), np.float32), S, tot[:, None]], axis=1)
    mass = np.maximum(np.diff(cum, axis=1), 0.0)
    good = tot > 0
    out = np.log1p(bins * (mass / np.where(good, tot, 1.0)[:, None])).astype(np.float32)
    out[~good] = 0.0
    return out


# --------------------------------------------------------------------------- structure levels
def _render(items: list, t: int, c: float, atr: float, mcfg: MapConfig, kmax: int) -> np.ndarray:
    bins = mcfg.bins
    if not items:
        return np.zeros(bins, np.float32)
    arr = np.asarray(items, dtype=np.float64)  # columns: price, time, k
    w = arr[:, 2] / kmax * np.exp(-(t - arr[:, 1]) / mcfg.level_decay_bars)
    span = mcfg.span_atr * atr
    idx = np.floor((arr[:, 0] - (c - span)) / (2 * span) * bins).astype(np.int64)
    m = (idx >= 0) & (idx < bins)
    return np.bincount(idx[m], weights=w[m], minlength=bins).astype(np.float32)


def _structure_layers(panel: MarketPanel, a: int, mcfg: MapConfig, atr_a: np.ndarray, t_pos: np.ndarray,
                      tmax: int, M: np.ndarray, ch0: int, comp: np.ndarray) -> None:
    """Walk bars in order keeping unbroken / broken swing levels; render at requested bars."""
    ks = list(mcfg.structure_ks)
    if not ks:
        return
    kmax = max(ks)
    nan_atr = np.full(panel.T, np.nan)
    new_hi: dict[int, list] = {}
    new_lo: dict[int, list] = {}
    with np.errstate(all="ignore"):
        for ki, k in enumerate(ks):
            hi, _, lo, _ = find_swings(panel.high[:, a], panel.low[:, a], nan_atr, k)
            for i in hi.tolist():  # confirmed at bar i + k (usable from then on)
                new_hi.setdefault(i + k, []).append((ki, float(panel.high[i, a]), k))
            for i in lo.tolist():
                new_lo.setdefault(i + k, []).append((ki, float(panel.low[i, a]), k))
    nk = len(ks)
    U_hi = [[] for _ in range(nk)]  # entries [price, conf_t, k]
    U_lo = [[] for _ in range(nk)]
    B_hi = [[] for _ in range(nk)]  # entries [price, break_t, k]
    B_lo = [[] for _ in range(nk)]
    close = panel.close[:, a]
    cap = mcfg.max_levels
    for t in range(tmax + 1):
        c = close[t]
        if np.isfinite(c):
            for ki in range(nk):
                for U, B, up in ((U_hi, B_hi, True), (U_lo, B_lo, False)):
                    u = U[ki]
                    if not u:
                        continue
                    keep = []
                    for e in u:
                        if (c > e[0]) if up else (c < e[0]):
                            B[ki].append([e[0], t, e[2]])
                        else:
                            keep.append(e)
                    if len(keep) != len(u):
                        U[ki] = keep
                        del B[ki][:-cap]
        for ki, p, k in new_hi.get(t, ()):
            if np.isfinite(p):
                U_hi[ki].append([p, t, k])
                del U_hi[ki][:-cap]
        for ki, p, k in new_lo.get(t, ()):
            if np.isfinite(p):
                U_lo[ki].append([p, t, k])
                del U_lo[ki][:-cap]
        n = t_pos[t]
        if n < 0 or not comp[t, a]:
            continue
        for j, lists in enumerate((U_hi, U_lo, B_hi, B_lo)):
            items = [e for lst in lists for e in lst]
            M[n, a, :, ch0 + j] = _render(items, t, c, atr_a[t], mcfg, kmax)


# --------------------------------------------------------------------------- public API
def build_market_map(panel: MarketPanel, fine: Optional[MarketPanel], mcfg: MapConfig, atr_period: int,
                     t_indices: Optional[np.ndarray] = None) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(M, ok)``: M float16 (N, A, bins, C); ok bool (N, A).

    ``fine=None`` uses the main panel's bars for every window (coarse fallback).
    """
    T, A, bins = panel.T, panel.A, mcfg.bins
    names = map_channel_names(mcfg)
    C = len(names)
    t_idx = np.arange(T) if t_indices is None else np.asarray(t_indices, dtype=np.int64)
    N = len(t_idx)
    M = np.zeros((N, A, bins, C), np.float16)
    ok = np.zeros((N, A), bool)
    if N == 0:
        return M, ok
    t_pos = np.full(T, -1, np.int64)
    t_pos[t_idx] = np.arange(N)

    atr, comp = atr_and_computable(panel, atr_period)
    ct_ns = _ns(panel.index) + int(panel.bar_delta.value)
    specs = [(i, int(timeframe_to_timedelta(w).value), True) for i, w in enumerate(mcfg.windows)]
    if mcfg.tpo_window:
        specs.append((len(mcfg.windows), int(timeframe_to_timedelta(mcfg.tpo_window).value), False))
    main_src = _Source(panel)
    fine_src = _Source(fine.select(panel.symbols) if list(fine.symbols) != list(panel.symbols) else fine) \
        if fine is not None else None

    # group windows by source; precompute window bounds for every t and coverage
    groups = []  # (src, channels, los (n_w, T), hi (T,), use_vol)
    cover = np.ones(T, bool)
    for use_fine in (True, False):
        sel = [s for s in specs if (fine_src is not None and s[1] <= FINE_MAX_WINDOW_NS) == use_fine]
        if not sel:
            continue
        src = fine_src if use_fine else main_src
        los = []
        hi = None
        for ch, w_ns, uv in sel:
            lo, hi = _window_bounds(src, ct_ns, w_ns)
            los.append(lo)
            cover &= (ct_ns - w_ns) >= src.idx_ns[0]
        groups.append((src, [s[0] for s in sel], np.stack(los), hi, [s[2] for s in sel]))

    # comp: computable cells (T, A)
    ok[:] = (comp & cover[:, None])[t_idx]
    edges_in = bin_edges_atr(mcfg)[1:-1].astype(np.float32)
    tmax = int(t_idx.max())
    ch_struct = C - len(STRUCT_CHANNELS)
    Mf = np.zeros((N, A, bins, C), np.float32)

    for a in range(A):
        cells = np.flatnonzero(comp[t_idx, a])
        for src, chs, los, hi, uv in groups:
            for n in cells.tolist():
                t = int(t_idx[n])
                rows = _profiles(src, a, panel.close[t, a], atr[t, a], los[:, t].tolist(), uv,
                                 int(hi[t]), edges_in, bins)
                Mf[n, a, :, chs] = rows
        _structure_layers(panel, a, mcfg, atr[:, a], t_pos, tmax, Mf, ch_struct, comp)
    np.clip(Mf[..., ch_struct:], 0.0, LAYER_CLIP, out=Mf[..., ch_struct:])
    M[:] = Mf.astype(np.float16)
    M[~ok] = 0
    return M, ok


def _cache_key(cfg: Config, panel: MarketPanel, fine: Optional[MarketPanel]) -> str:
    payload = {
        "symbols": list(panel.symbols),
        "timeframe": panel.timeframe,
        "first": str(panel.index[0]) if panel.T else None,
        "last": str(panel.index[-1]) if panel.T else None,
        "fine_tf": cfg.market_map.fine_timeframe,
        "fine_last": None if fine is None or fine.T == 0 else str(fine.index[-1]),
        "fine_used": fine is not None,
        "map": json.loads(cfg.market_map.model_dump_json(exclude=FORECAST_FIELDS)),
        "atr_period": cfg.labels.atr_period,
    }
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def build_market_map_cached(cfg: Config, panel: MarketPanel,
                            fine: Optional[MarketPanel]) -> tuple[np.ndarray, np.ndarray]:
    """Full-panel map with a disk cache at ``<data_dir>/cache/map_<hash>.npz``."""
    path = Path(cfg.data.data_dir) / "cache" / f"map_{_cache_key(cfg, panel, fine)}.npz"
    if path.exists():
        try:
            with np.load(path) as z:
                return z["M"], z["ok"]
        except Exception as e:  # corrupt cache: rebuild
            log.warning("market map cache unreadable (%s); rebuilding", e)
    M, ok = build_market_map(panel, fine, cfg.market_map, cfg.labels.atr_period)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez_compressed(tmp, M=M, ok=ok)
        tmp.replace(path)
    except Exception as e:
        log.warning("could not write market map cache %s: %s", path, e)
    return M, ok
