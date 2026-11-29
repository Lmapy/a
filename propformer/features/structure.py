"""Causal market-structure features: swing points, break of structure (BOS), trend labels.

Swing semantics follow ``research.structure.find_swings``: pivot i is a swing high when
``high[i] == max(high[i-k..i+k])`` and ``high[i] > max(high[i-k..i-1])``; it is confirmed at bar
i+k and may only be used by bars >= i+k (its effect enters at the close of i+k, after the
break check of that bar). Everything at bar t depends on data <= t only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import FeatureConfig
from ..research.structure import find_swings
from ..types import MarketPanel

ATR_PERIOD = 14
_PER_K = ("dist_high", "dist_low", "bos", "from_level", "trend", "break_dist")


def structure_feature_names(cfg: FeatureConfig) -> list[str]:
    names = [f"st{k}_{s}" for k in cfg.structure_ks for s in _PER_K]
    return names + ["ema_trend"]


def _atr(panel: MarketPanel) -> np.ndarray:
    h, l, c = panel.high, panel.low, panel.close
    pc = np.vstack([np.full((1, panel.A), np.nan), c[:-1]])
    tr = np.maximum.reduce([h - l, np.abs(h - pc), np.abs(l - pc)])
    return pd.DataFrame(tr).rolling(ATR_PERIOD, min_periods=ATR_PERIOD).mean().to_numpy(np.float64)


def _one_asset(high, low, close, atr, k: int) -> dict[str, np.ndarray]:
    n = len(close)
    out = {s: np.full(n, np.nan) for s in _PER_K}
    hi_idx, _, lo_idx, _ = find_swings(high, low, atr, k)
    hi_at = {int(i) + k: int(i) for i in hi_idx}  # confirmation bar -> pivot bar
    lo_at = {int(i) + k: int(i) for i in lo_idx}
    SH = SL = np.nan
    sh_lab = sl_lab = 0  # +1 HH/HL, -1 LH/LL, 0 unknown
    act_h = act_l = np.nan  # active (unbroken) levels
    d, Lb, tb, bd = 0, 0.0, 0, 0.0
    have_sh = have_sl = False
    decay = 1.0 / (2 * k)
    for t in range(n):
        c = close[t]
        if c == c:  # breaks vs levels known before t
            if act_h == act_h and c > act_h:
                d, Lb, tb = 1, act_h, t
                bd = (c - Lb) / atr[t] if atr[t] == atr[t] and atr[t] > 0 else np.nan
                act_h = np.nan
            elif act_l == act_l and c < act_l:
                d, Lb, tb = -1, act_l, t
                bd = (Lb - c) / atr[t] if atr[t] == atr[t] and atr[t] > 0 else np.nan
                act_l = np.nan
        i = hi_at.get(t)
        if i is not None:
            v = high[i]
            if have_sh:
                sh_lab = 1 if v > SH else -1
            SH, have_sh, act_h = v, True, v
        i = lo_at.get(t)
        if i is not None:
            v = low[i]
            if have_sl:
                sl_lab = 1 if v > SL else -1
            SL, have_sl, act_l = v, True, v
        a = atr[t]
        if not (have_sh and have_sl and c == c and a == a and a > 0):
            continue
        out["dist_high"][t] = (c - SH) / a
        out["dist_low"][t] = (c - SL) / a
        if d == 0:
            out["bos"][t] = out["from_level"][t] = out["break_dist"][t] = 0.0
        else:
            out["bos"][t] = d * np.exp(-(t - tb) * decay)
            out["from_level"][t] = d * (c - Lb) / a
            out["break_dist"][t] = min(max(bd, 0.0), 5.0) if bd == bd else np.nan
        out["trend"][t] = 1.0 if (sh_lab == 1 and sl_lab == 1) else (-1.0 if (sh_lab == -1 and sl_lab == -1) else 0.0)
    return out


def structure_features(panel: MarketPanel, cfg: FeatureConfig) -> dict[str, np.ndarray]:
    """Name -> (T, A) float64 arrays; NaN during warm-up."""
    T, A = panel.T, panel.A
    atr = _atr(panel)
    feats: dict[str, np.ndarray] = {}
    for k in cfg.structure_ks:
        for s in _PER_K:
            feats[f"st{k}_{s}"] = np.full((T, A), np.nan)
        for a in range(A):
            r = _one_asset(panel.high[:, a], panel.low[:, a], panel.close[:, a], atr[:, a], k)
            for s in _PER_K:
                feats[f"st{k}_{s}"][:, a] = r[s]
    c = pd.DataFrame(panel.close)
    ef = c.ewm(span=cfg.trend_ema_fast, adjust=False, min_periods=cfg.trend_ema_fast).mean().to_numpy()
    es = c.ewm(span=cfg.trend_ema_slow, adjust=False, min_periods=cfg.trend_ema_slow).mean().to_numpy()
    with np.errstate(all="ignore"):
        feats["ema_trend"] = np.where(atr > 0, (ef - es) / atr, np.nan)
    return feats
