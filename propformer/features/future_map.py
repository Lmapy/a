"""Forecast targets for the market-map price axis: where price will / will not go over the next H bars.

At main bar ``t`` and asset ``a`` the grid is the input map's (centre ``close_t``, unit ``ATR_t``,
``bins`` slots over +/- ``span_atr``). Targets (all strictly in the FUTURE of the close of bar ``t``):

* ``reach_up`` / ``reach_dn``: max high / min low of main bars ``t+1..t+H`` relative to ``close_t`` in ATR.
* ``occ``: time-at-price over the same window from FINE bars (weight 1 each, spread uniformly over its
  [low, high]) on the map's bin edges. Slot 0 = below -span, slots 1..bins = the grid, slot bins+1 = above.
* ``ok``: reach finite and at least ``MIN_FINE_FRAC`` of the expected fine bars present.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Optional

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ..config import Config, MapConfig
from ..types import MarketPanel
from ..utils import get_logger
from .market_map import _ns, atr_and_computable, bin_edges_atr, bin_offsets_atr  # noqa: F401  (re-export)

log = get_logger(__name__)

MIN_FINE_FRAC = 0.8


def touch_targets(reach_up: np.ndarray, reach_dn: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """bool (..., bins): bin centre inside the reached range [-reach_dn, reach_up] (NaN reach -> False)."""
    with np.errstate(invalid="ignore"):
        return (offsets <= reach_up[..., None]) & (offsets >= -reach_dn[..., None])


def _occupancy(low: np.ndarray, high: np.ndarray, w: np.ndarray, edges: np.ndarray, zr: np.ndarray) -> np.ndarray:
    """(bins + 2,) normalised time-at-price from fine bars given in ATR units (low/high/weights (n,))."""
    d = np.maximum(high - low, 1e-9)
    frac = np.clip((edges[None, :] - low[:, None]) / d[:, None], 0.0, 1.0)  # (n, bins + 1) mass below edge
    if zr.any():  # zero-range bars: all weight in the containing slot
        frac[zr] = (edges[None, :] > low[zr][:, None]).astype(np.float64)
    cum = w @ frac
    tot = w.sum()
    full = np.concatenate([[0.0], cum, [tot]])
    return np.maximum(np.diff(full), 0.0) / tot


def build_future_targets(panel: MarketPanel, fine: Optional[MarketPanel], mcfg: MapConfig, atr_period: int,
                         horizon: int) -> dict:
    """Targets over (T, A): see the module docstring. ``fine=None`` falls back to main bars."""
    T, A, bins, H = panel.T, panel.A, mcfg.bins, int(horizon)
    reach_up = np.full((T, A), np.nan, np.float32)
    reach_dn = np.full((T, A), np.nan, np.float32)
    occ = np.zeros((T, A, bins + 2), np.float16)
    ok = np.zeros((T, A), bool)
    if T <= H or H < 1:
        return {"reach_up": reach_up, "reach_dn": reach_dn, "occ": occ, "ok": ok}

    atr, comp = atr_and_computable(panel, atr_period)
    close = panel.close
    v = panel.valid()
    hi_m = np.where(v, panel.high, np.nan)
    lo_m = np.where(v, panel.low, np.nan)
    n = T - H  # t = 0 .. T-H-1 have a full future window
    fut_hi = sliding_window_view(hi_m, H, axis=0)[1:].max(axis=-1)  # (n, A): bars t+1..t+H, NaN-propagating
    fut_lo = sliding_window_view(lo_m, H, axis=0)[1:].min(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        ru = (fut_hi - close[:n]) / atr[:n]
        rd = (close[:n] - fut_lo) / atr[:n]
    good = comp[:n] & np.isfinite(ru) & np.isfinite(rd)
    reach_up[:n] = np.where(good, ru, np.nan)
    reach_dn[:n] = np.where(good, rd, np.nan)

    # ---- occupancy from fine bars
    src = fine.select(panel.symbols) if fine is not None and list(fine.symbols) != list(panel.symbols) else fine
    if src is None:
        src = panel
    fidx = _ns(src.index)
    fdelta = int(src.bar_delta.value)
    ct = _ns(panel.index) + int(panel.bar_delta.value)  # close time of main bars
    t_all = np.arange(n)
    lo_i = np.searchsorted(fidx, ct[t_all], side="left")  # fine open >= close of t
    hi_i = np.searchsorted(fidx, ct[t_all + H] - fdelta, side="right")  # fine close <= close of t+H
    expected = max(1.0, H * int(panel.bar_delta.value) / fdelta)
    fok = src.valid()
    fl = np.ascontiguousarray(np.where(fok, src.low, 0.0).T)  # (A, Tf)
    fh = np.ascontiguousarray(np.where(fok, src.high, 0.0).T)
    fw = np.ascontiguousarray(fok.T.astype(np.float64))
    cs = np.concatenate([np.zeros((1, A)), np.cumsum(fok, axis=0)], axis=0)  # (Tf + 1, A)
    edges = bin_edges_atr(mcfg)
    for a in range(A):
        cnt = cs[hi_i, a] - cs[lo_i, a]
        enough = good[:, a] & (cnt >= MIN_FINE_FRAC * expected)
        for t in np.flatnonzero(enough).tolist():
            lo, hi = lo_i[t], hi_i[t]
            c, u = close[t, a], atr[t, a]
            l = (fl[a, lo:hi] - c) / u
            h = (fh[a, lo:hi] - c) / u
            occ[t, a] = _occupancy(l, h, fw[a, lo:hi], edges, h <= l)
        ok[:n, a] = enough
    return {"reach_up": reach_up, "reach_dn": reach_dn, "occ": occ, "ok": ok}


def _cache_key(cfg: Config, panel: MarketPanel, fine: Optional[MarketPanel]) -> str:
    m = cfg.market_map
    payload = {
        "kind": "future", "symbols": list(panel.symbols), "timeframe": panel.timeframe,
        "first": str(panel.index[0]) if panel.T else None, "last": str(panel.index[-1]) if panel.T else None,
        "fine_tf": m.fine_timeframe, "fine_last": None if fine is None or fine.T == 0 else str(fine.index[-1]),
        "fine_first": None if fine is None or fine.T == 0 else str(fine.index[0]),
        "fine_used": fine is not None, "bins": m.bins, "span_atr": m.span_atr,
        "atr_period": cfg.labels.atr_period, "horizon": cfg.labels.horizon_bars,
    }
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def build_future_targets_cached(cfg: Config, panel: MarketPanel, fine: Optional[MarketPanel]) -> dict:
    """Full-panel targets with a disk cache at ``<data_dir>/cache/future_<hash>.npz``."""
    path = Path(cfg.data.data_dir) / "cache" / f"future_{_cache_key(cfg, panel, fine)}.npz"
    keys = ("reach_up", "reach_dn", "occ", "ok")
    if path.exists():
        try:
            with np.load(path) as z:
                return {k: z[k] for k in keys}
        except Exception as e:  # corrupt cache: rebuild
            log.warning("future map cache unreadable (%s); rebuilding", e)
    out = build_future_targets(panel, fine, cfg.market_map, cfg.labels.atr_period, cfg.labels.horizon_bars)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez_compressed(tmp, **out)
        tmp.replace(path)
    except Exception as e:
        log.warning("could not write future map cache %s: %s", path, e)
    return out
