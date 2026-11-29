"""Triple-barrier labels for the exact ATR bracket the strategy trades (see DESIGN.md 5.2)."""
from __future__ import annotations

import numpy as np

from ..config import LabelConfig
from ..types import CLASS_SL, CLASS_TIMEOUT, CLASS_TP, Labels, MarketPanel
from .engineering import compute_atr


def _side(sign: int, E, d_sl, tp_r, O, Hh, Ll, Cc, n: int, H: int, ok: np.ndarray):
    """Walk H bars for one side. Arrays are (n, A); returns (cls, R)."""
    cls = np.full(E.shape, -1, dtype=np.int64)
    R = np.full(E.shape, np.nan)
    active = ok.copy()
    sl = E - sign * d_sl
    tp = E + sign * d_sl * tp_r
    for j in range(1, H + 1):
        oj, hj, lj = O[j:j + n], Hh[j:j + n], Ll[j:j + n]
        adverse, favour = (lj, hj) if sign > 0 else (hj, lj)
        if j > 1:
            gap_sl = active & (sign * (oj - sl) <= 0)
            gap_tp = active & ~gap_sl & (sign * (oj - tp) >= 0)
            for m in (gap_sl, gap_tp):
                R[m] = (sign * (oj - E) / d_sl)[m]
            cls[gap_sl] = CLASS_SL
            cls[gap_tp] = CLASS_TP
            active &= ~(gap_sl | gap_tp)
        hit_sl = active & (sign * (adverse - sl) <= 0)  # SL before TP on the same bar
        hit_tp = active & ~hit_sl & (sign * (favour - tp) >= 0)
        cls[hit_sl] = CLASS_SL
        R[hit_sl] = -1.0
        cls[hit_tp] = CLASS_TP
        R[hit_tp] = tp_r
        active &= ~(hit_sl | hit_tp)
    cls[active] = CLASS_TIMEOUT
    R[active] = (sign * (Cc[H:H + n] - E) / d_sl)[active]
    return cls, R


def build_labels(panel: MarketPanel, cfg: LabelConfig) -> Labels:
    """Triple-barrier outcomes for long and short trades decided at the close of each bar."""
    T, A, H = panel.T, panel.A, cfg.horizon_bars
    atr = compute_atr(panel, cfg.atr_period)
    long_cls = np.full((T, A), -1, dtype=np.int64)
    short_cls = np.full((T, A), -1, dtype=np.int64)
    long_r = np.full((T, A), np.nan, dtype=np.float32)
    short_r = np.full((T, A), np.nan, dtype=np.float32)
    valid = np.zeros((T, A), dtype=bool)
    n = T - H
    if n > 0:
        bar_ok = panel.valid()
        cs = np.vstack([np.zeros((1, A), dtype=np.int64), np.cumsum(bar_ok, axis=0)])
        # bars t+1..t+H all present  <=>  cs[t+H+1]-cs[t+1] == H
        full = (cs[H + 1:H + 1 + n] - cs[1:1 + n]) == H
        a = atr[:n]
        with np.errstate(invalid="ignore"):
            ok = full & np.isfinite(a) & (a > 0)
        a_safe = np.where(ok, a, 1.0)
        d_sl = cfg.sl_atr_mult * a_safe
        tp_r = cfg.tp_r
        E = np.where(ok, panel.open[1:1 + n], 1.0)
        O, Hh, Ll, Cc = (np.where(bar_ok, x, 1.0) for x in (panel.open, panel.high, panel.low, panel.close))
        for sign, cls_out, r_out in ((1, long_cls, long_r), (-1, short_cls, short_r)):
            cls, R = _side(sign, E, d_sl, tp_r, O, Hh, Ll, Cc, n, H, ok)
            cls_out[:n] = cls
            r_out[:n] = R.astype(np.float32)
        valid[:n] = ok
    return Labels(long_cls=long_cls, short_cls=short_cls, long_r=long_r, short_r=short_r,
                  atr=atr, valid=valid)
