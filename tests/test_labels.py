from __future__ import annotations

import numpy as np
import pandas as pd

from propformer.config import LabelConfig
from propformer.features import build_labels
from propformer.types import CLASS_SL, CLASS_TIMEOUT, CLASS_TP, MarketPanel

N = 40
ATR_P = 4
H = 6
CFG = LabelConfig(atr_period=ATR_P, tp_atr_mult=2.0, sl_atr_mult=1.0, horizon_bars=H)  # tp_R = 2
T0 = 10  # decision bar; ATR there == 2.0 (H-L = 2 on flat bars)


def make_panel(overrides: dict[int, tuple[float, float, float, float]] | None = None, nan_bars=()):
    """Flat price 100 with high=101, low=99 (ATR = 2); overrides = {bar: (o,h,l,c)}."""
    o = np.full((N, 1), 100.0)
    h = np.full((N, 1), 101.0)
    l = np.full((N, 1), 99.0)
    c = np.full((N, 1), 100.0)
    for k, (a, b, d, e) in (overrides or {}).items():
        o[k, 0], h[k, 0], l[k, 0], c[k, 0] = a, b, d, e
    for k in nan_bars:
        o[k] = h[k] = l[k] = c[k] = np.nan
    idx = pd.date_range("2024-01-01", periods=N, freq="1h", tz="UTC")
    return MarketPanel(index=idx, symbols=["X"], timeframe="1h", open=o, high=h, low=l, close=c,
                       volume=np.ones((N, 1)), funding=np.zeros((N, 1)))


def lab(panel):
    return build_labels(panel, CFG)


def test_atr_sanity():
    lb = lab(make_panel())
    assert lb.atr[T0, 0] == 2.0
    assert np.isnan(lb.atr[ATR_P - 2, 0])


def test_tp_long_and_short_mirror():
    # entry 100, d_sl=2 (SL 98), TP 104. bar T0+2 spikes up to 104.5 (long TP), short SL at 102.
    p = make_panel({T0 + 2: (100, 104.5, 100, 103)})
    lb = lab(p)
    assert lb.long_cls[T0, 0] == CLASS_TP and lb.long_r[T0, 0] == 2.0
    assert lb.short_cls[T0, 0] == CLASS_SL and lb.short_r[T0, 0] == -1.0


def test_sl_long_and_short_tp():
    p = make_panel({T0 + 3: (100, 100.5, 97.5, 98.5)})
    lb = lab(p)
    assert lb.long_cls[T0, 0] == CLASS_SL and lb.long_r[T0, 0] == -1.0
    # short TP is 96 and low only reaches 97.5; short SL 102 not hit -> timeout
    assert lb.short_cls[T0, 0] == CLASS_TIMEOUT
    p = make_panel({T0 + 3: (100, 100.5, 95.5, 96.5)})  # short TP hit, long SL hit (same bar low 95.5<=98)
    lb = lab(p)
    assert lb.short_cls[T0, 0] == CLASS_TP and lb.short_r[T0, 0] == 2.0


def test_same_bar_tie_is_sl():
    p = make_panel({T0 + 2: (100, 105, 97, 100)})
    lb = lab(p)
    assert lb.long_cls[T0, 0] == CLASS_SL and lb.long_r[T0, 0] == -1.0
    assert lb.short_cls[T0, 0] == CLASS_SL  # short SL 102 hit, short TP 96 also hit -> SL first


def test_gap_through_stop_exits_at_open():
    # bar T0+3 opens at 95 (below SL 98): exit at open, R = (95-100)/2 = -2.5
    p = make_panel({T0 + 3: (95, 96, 94, 95)})
    lb = lab(p)
    assert lb.long_cls[T0, 0] == CLASS_SL
    assert np.isclose(lb.long_r[T0, 0], -2.5)
    assert lb.short_cls[T0, 0] == CLASS_TP
    assert np.isclose(lb.short_r[T0, 0], 2.5)  # gap beyond short TP (96) -> exit at open


def test_first_bar_open_is_entry_not_gap():
    # open[t+1] itself far away: it defines the entry, barriers are relative to it
    p = make_panel({T0 + 1: (110, 111, 109, 110), **{k: (110, 111, 109, 110) for k in range(T0 + 2, N)}})
    lb = lab(p)
    assert lb.long_cls[T0, 0] == CLASS_TIMEOUT


def test_timeout_r():
    p = make_panel({T0 + H: (100, 101, 99, 101)})  # close[t+H]=101 -> R = +0.5 long, -0.5 short
    lb = lab(p)
    assert lb.long_cls[T0, 0] == CLASS_TIMEOUT and np.isclose(lb.long_r[T0, 0], 0.5)
    assert lb.short_cls[T0, 0] == CLASS_TIMEOUT and np.isclose(lb.short_r[T0, 0], -0.5)


def test_last_h_bars_invalid():
    lb = lab(make_panel())
    assert not lb.valid[N - H:, 0].any()
    assert (lb.long_cls[N - H:, 0] == -1).all() and np.isnan(lb.short_r[N - H:, 0]).all()
    assert lb.valid[N - H - 1, 0]


def test_missing_bars_invalid():
    lb = lab(make_panel(nan_bars=[T0 + 3]))
    # decisions t with t+1..t+H covering the missing bar are invalid
    for t in range(T0 + 3 - H, T0 + 3):
        assert not lb.valid[t, 0] and lb.long_cls[t, 0] == -1 and np.isnan(lb.long_r[t, 0])
    assert lb.valid[T0 + 3 - H - 1, 0] or np.isnan(lb.atr[T0 + 3 - H - 1, 0])
    assert not lb.valid[T0 + 3, 0]  # bar t itself missing -> ATR NaN window


def test_dtypes_shapes():
    lb = lab(make_panel())
    assert lb.long_cls.dtype == np.int64 and lb.long_r.dtype == np.float32
    assert lb.long_cls.shape == lb.atr.shape == lb.valid.shape == (N, 1)
