"""Causal market-structure detection: swings (pivots), confirmation, BOS events."""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view as _swv

EVENT_COLS = ["symbol", "tf", "k", "t_break", "time", "direction", "level", "swing_idx", "swing_age_bars",
              "swing_label", "prominence_atr", "break_dist_atr", "break_body_frac", "atr_b", "trend_dir",
              "aligned", "choch", "hour", "year"]


def true_range(high, low, close) -> np.ndarray:
    pc = np.concatenate([[np.nan], close[:-1]])
    tr = np.maximum(high - low, np.maximum(np.abs(high - pc), np.abs(low - pc)))
    tr[0] = high[0] - low[0]
    return tr


def atr(high, low, close, period: int = 14) -> np.ndarray:
    """Simple rolling mean of true range; known at the bar's close; NaN for the first period-1 bars."""
    tr = true_range(high, low, close)
    out = np.full(len(tr), np.nan)
    if len(tr) >= period:
        cs = np.cumsum(np.insert(tr, 0, 0.0))
        out[period - 1:] = (cs[period:] - cs[:-period]) / period
    return out


def ema(x, span: int) -> np.ndarray:
    return pd.Series(x).ewm(span=span, adjust=False).mean().to_numpy()


def find_swings(high, low, atr_arr, k: int):
    """Return (hi_idx, hi_prom, lo_idx, lo_prom). Pivot i is confirmed at bar i+k (usable by bars > i+k)."""
    n = len(high)
    e = np.array([], dtype=np.int64)
    if n < 2 * k + 1:
        return e, np.array([]), e, np.array([])
    c = np.arange(k, n - k)
    wh, wl = _swv(high, 2 * k + 1), _swv(low, 2 * k + 1)
    lh = _swv(high, k).max(1)[: n - 2 * k]  # max high[i-k..i-1]
    ll = _swv(low, k).min(1)[: n - 2 * k]
    hc, lc = high[c], low[c]
    wmax, wmin = wh.max(1), wl.min(1)
    is_h = (hc == wmax) & (hc > lh)
    is_l = (lc == wmin) & (lc < ll)
    with np.errstate(invalid="ignore", divide="ignore"):
        ph = (hc - wmin) / atr_arr[c]
        pl = (wmax - lc) / atr_arr[c]
    return c[is_h], ph[is_h], c[is_l], pl[is_l]


def _side_breaks(close, level_idx, level_price, k, direction, n):
    """Event-driven break search for one side. Returns list of (t_break, swing_pos).

    A swing confirmed at c is the active level for checks at bars c+1.. up to and including the next
    swing's confirmation bar (breaks are checked BEFORE the newer swing replaces it). Broken once only.
    """
    out = []
    conf = level_idx + k
    m = len(level_idx)
    for a in range(m):
        c = conf[a]
        end = conf[a + 1] if a + 1 < m else n - 1
        if end <= c:
            continue
        seg = close[c + 1: end + 1]
        hit = (seg > level_price[a]) if direction > 0 else (seg < level_price[a])
        if hit.size and hit.any():
            out.append((c + 1 + int(hit.argmax()), a))
    return out


def bos_events(open_, high, low, close, close_times, symbol: str, tf: str, k: int) -> pd.DataFrame:
    """All BOS events for one symbol at strength k (fully causal)."""
    n = len(close)
    A = atr(high, low, close, 14)
    e50, e200 = ema(close, 50), ema(close, 200)
    hi, hp, lo, lp = find_swings(high, low, A, k)
    rows = []
    for direction, idx, prom, px in ((1, hi, hp, high), (-1, lo, lp, low)):
        if len(idx) == 0:
            continue
        lvl = px[idx]
        prev = np.concatenate([[np.nan], lvl[:-1]])
        if direction > 0:
            lab = np.where(np.isnan(prev), "NA", np.where(lvl > prev, "HH", "LH"))
        else:
            lab = np.where(np.isnan(prev), "NA", np.where(lvl < prev, "LL", "HL"))
        for t, a in _side_breaks(close, idx, lvl, k, direction, n):
            rows.append((t, direction, lvl[a], int(idx[a]), lab[a], prom[a]))
    if not rows:
        return pd.DataFrame(columns=EVENT_COLS)
    cols = ["t_break", "direction", "level", "swing_idx", "swing_label", "prominence_atr"]
    df = pd.DataFrame(rows, columns=cols).sort_values(["t_break", "direction"], kind="stable").reset_index(drop=True)
    t = df.t_break.to_numpy()
    d = df.direction.to_numpy()
    ab = A[t]
    rng = high[t] - low[t]
    td = np.sign(e50[t] - e200[t]).astype(int)
    prev_dir = np.concatenate([[0], d[:-1]])
    times = pd.DatetimeIndex(close_times)[t]
    df.insert(0, "symbol", symbol)
    df.insert(1, "tf", tf)
    df.insert(2, "k", k)
    df["time"] = times
    df["swing_age_bars"] = t - df.swing_idx.to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        df["break_dist_atr"] = d * (close[t] - df.level.to_numpy()) / ab
    df["break_body_frac"] = np.where(rng > 0, np.abs(close[t] - open_[t]) / np.where(rng > 0, rng, 1.0), 0.0)
    df["atr_b"] = ab
    df["trend_dir"] = td
    df["aligned"] = d == td
    df["choch"] = (prev_dir != 0) & (prev_dir == -d)
    df["hour"] = times.hour.to_numpy()
    df["year"] = times.year.to_numpy()
    df = df[np.isfinite(df.atr_b) & (df.atr_b > 0)].reset_index(drop=True)
    return df[EVENT_COLS]
