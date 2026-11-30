"""Market-structure / BOS retest research: pivots, BOS, causality, trade simulators, baseline."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from propformer.research.retest import (OUT_SL, OUT_TIMEOUT, OUT_TP, Costs, baseline_trades, chase_trades,
                                        retest_trades)
from propformer.research.structure import atr, bos_events, find_swings

ZERO = Costs(0.0, 0.0, 0.0, 0.0)


def _times(n):
    return pd.date_range("2022-01-01", periods=n, freq="1h", tz="UTC") + pd.Timedelta("1h")


def _flat(n, hi=101.0, lo=99.0, cl=100.0):
    return (np.full(n, cl), np.full(n, hi), np.full(n, lo), np.full(n, cl))


# ----------------------------------------------------------------------------- pivots
def test_pivot_and_confirmation_index():
    n = 30
    A = np.ones(n)
    h = np.full(n, 10.0)
    l = np.full(n, 9.0)
    h[10] = 15.0  # swing high
    l[10] = 8.0
    l[20] = 5.0   # swing low
    hi, hp, lo, lp = find_swings(h, l, A, 3)
    assert 10 in hi and 20 in lo
    assert (hi + 3).tolist() == [13]  # confirmed at i+k
    # prominence = (high[i] - min(low[i-k..i+k])) / ATR[i]
    assert hp[0] == pytest.approx((15.0 - 8.0) / 1.0)
    # equal highs: strict on the left -> a plateau is not a pivot at its second bar
    h2 = np.full(n, 10.0)
    h2[10] = h2[11] = 15.0
    hi2, *_ = find_swings(h2, l * 0 + 9.0, A, 3)
    assert list(hi2) == [10]


def _bull_path():
    n = 40
    o, h, l, c = _flat(n)
    h[12] = 105.0
    h[20] = 110.0
    h[26] = 108.0
    h[30], c[30] = 109.5, 109.0
    h[31], c[31] = 112.0, 112.0
    return o, h, l, c


def test_bos_confirmation_labels_and_once():
    o, h, l, c = _bull_path()
    ev = bos_events(o, h, l, c, _times(len(c)), "X", "1h", 2)
    assert len(ev) == 1
    e = ev.iloc[0]
    assert e.t_break == 30 and e.direction == 1 and e.level == 108.0 and e.swing_idx == 26
    assert e.t_break > e.swing_idx + 2  # never before confirmation
    assert e.swing_label == "LH"
    # labels of earlier swings
    hi, *_ = find_swings(h, l, atr(h, l, c), 2)
    assert list(hi)[:3] == [12, 20, 26]


def test_bos_first_close_beyond_level_only_once_and_hh():
    n = 40
    o, h, l, c = _flat(n)
    h[12] = 105.0
    h[20] = 110.0
    c[24], h[24] = 110.0, 110.0  # equal to level: not a break
    c[25], h[25] = 110.5, 111.0  # first close beyond
    c[26], h[26] = 112.0, 112.0  # already broken: no second event
    ev = bos_events(o, h, l, c, _times(n), "X", "1h", 2)
    assert ev.t_break.tolist() == [25]
    assert ev.swing_label.iloc[0] == "HH" and ev.level.iloc[0] == 110.0
    assert ev.break_dist_atr.iloc[0] == pytest.approx(0.5 / ev.atr_b.iloc[0])
    assert ev.hour.iloc[0] == _times(n)[25].hour


def test_bearish_mirror():
    o, h, l, c = _bull_path()
    ev = bos_events(o, h, l, c, _times(len(c)), "X", "1h", 2)
    evb = bos_events(200 - o, 200 - l, 200 - h, 200 - c, _times(len(c)), "X", "1h", 2)
    assert evb.t_break.tolist() == ev.t_break.tolist() and evb.direction.iloc[0] == -1
    assert evb.swing_label.iloc[0] == "HL"
    assert evb.level.iloc[0] == pytest.approx(200 - ev.level.iloc[0])


def _rw(n, seed=1):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    o = np.concatenate([[100.0], c[:-1]])
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.004, n)))
    l = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.004, n)))
    return o, h, l, c


@pytest.mark.parametrize("k", [3, 10])
def test_causality_truncation(k):
    o, h, l, c = _rw(4000)
    tm = _times(4000)
    full = bos_events(o, h, l, c, tm, "X", "1h", k)
    n = 2500
    part = bos_events(o[:n], h[:n], l[:n], c[:n], tm[:n], "X", "1h", k)
    ref = full[full.t_break < n].reset_index(drop=True)
    assert len(ref) > 20
    pd.testing.assert_frame_equal(ref, part)


# ----------------------------------------------------------------------------- simulators
def _path(n=30):
    """Quiet path around 103: no retest, no stop, no target (lows 102.5 > E, highs < T)."""
    o = np.full(n, 103.0)
    h = np.full(n, 103.5)
    l = np.full(n, 102.5)
    c = np.full(n, 103.0)
    return o, h, l, c


def _ev(t=5, L=100.0, atr_b=2.0, d=1.0):
    return dict(t=np.array([t]), L=np.array([L]), atr_b=np.array([atr_b]), d=np.array([d]))


def _run(o, h, l, c, z=0.5, s=1.0, rs=(2.0,), hold=5, d=1.0, costs=ZERO):
    return retest_trades(o, h, l, c, _ev(d=d), z, s, list(rs), 10, hold, costs)


def _mirror(o, h, l, c):
    return 200 - o, 200 - l, 200 - h, 200 - c


def test_exact_fill_and_take_profit():
    # E = 101, S = 98, D = 3, T(2R) = 107.  Entry bar 6 opens above E, trades down to 100.5, spikes to 110.
    o, h, l, c = _path()
    o[6], l[6], h[6], c[6] = 103.0, 100.5, 110.0, 104.0
    h[8] = 107.0
    for d, args in ((1.0, (o, h, l, c)), (-1.0, _mirror(o, h, l, c))):
        r = _run(*args, d=d)
        fr, sim = r["fr"], r["sim"]
        assert fr["retested"][0] and fr["bars"][0] == 1
        assert fr["F"][0] == pytest.approx(101.0 if d > 0 else 99.0)
        assert fr["away_atr"][0] == pytest.approx((103.5 - 100.0) / 2.0) or d < 0
        assert sim["outcome"][0, 0] == OUT_TP  # the 110 spike on the entry bar is ignored
        assert sim["gross_r"][0, 0] == pytest.approx(2.0)
        assert sim["bars_in_trade"][0, 0] == 2


def test_fill_at_open_when_open_below_limit():
    o, h, l, c = _path()
    o[6], l[6], h[6], c[6] = 100.8, 100.2, 101.5, 101.0
    r = _run(o, h, l, c)
    assert r["fr"]["F"][0] == pytest.approx(100.8)
    assert r["fr"]["away_atr"][0] == pytest.approx((103.5 - 100.0) / 2.0)  # max(high[t..j-1]) = high[5]


def test_stop_on_entry_bar():
    o, h, l, c = _path()
    o[6], l[6], h[6], c[6] = 103.0, 97.5, 108.0, 104.0
    r = _run(o, h, l, c)
    assert r["sim"]["outcome"][0, 0] == OUT_SL
    assert r["sim"]["gross_r"][0, 0] == pytest.approx(-1.0)
    assert r["sim"]["bars_in_trade"][0, 0] == 0


def test_stop_before_target_same_bar_and_gap_stop():
    o, h, l, c = _path()
    o[6], l[6], h[6], c[6] = 103.0, 100.5, 103.5, 103.0
    o[7], h[7], l[7], c[7] = 103.0, 108.0, 97.0, 100.0  # both levels touched: stop wins
    r = _run(o, h, l, c)
    assert r["sim"]["outcome"][0, 0] == OUT_SL and r["sim"]["gross_r"][0, 0] == pytest.approx(-1.0)
    o[7], h[7], l[7] = 96.0, 108.0, 95.0  # gap through the stop: exit at the open
    r = _run(o, h, l, c)
    assert r["sim"]["gross_r"][0, 0] == pytest.approx((96.0 - 101.0) / 3.0)


def test_timeout_and_censoring_and_costs():
    o, h, l, c = _path()
    o[6], l[6], h[6], c[6] = 103.0, 100.5, 103.5, 103.0
    c[11] = 104.0  # j=6, hold=5 -> exit at close[11]
    r = _run(o, h, l, c)
    assert r["sim"]["outcome"][0, 0] == OUT_TIMEOUT
    assert r["sim"]["gross_r"][0, 0] == pytest.approx((104.0 - 101.0) / 3.0)
    r = _run(o, h, l, c, hold=40)  # j + hold beyond the data -> censored
    assert not r["sim"]["ok"][0]
    cs = Costs(taker=0.001, maker=0.0004, slippage=0.0002, stop_slippage=0.0005)
    r = _run(o, h, l, c, costs=cs)
    exit_px = 104.0 * (1 - 0.0002)
    expect = (exit_px - 101.0 - 0.0004 * 101.0 - 0.001 * exit_px) / 3.0
    assert r["sim"]["net_r"][0, 0] == pytest.approx(expect)


def test_new_extreme_flag():
    o, h, l, c = _path()
    o[6], l[6], h[6], c[6] = 103.0, 100.5, 103.5, 103.0
    h[8] = 104.0  # > pre-retest extreme 103.5 (max high[5..5]) -> new extreme
    assert _run(o, h, l, c)["sim"]["new_extreme"][0, 0]
    h[8] = 103.4
    assert not _run(o, h, l, c)["sim"]["new_extreme"][0, 0]


def test_chase_mode():
    o, h, l, c = _path()
    c[5] = 104.0  # entry = 104 (no slippage in ZERO), S = 100 - 1*2 = 98, D = 6, T(1R) = 110
    h[7] = 110.0
    r = chase_trades(o, h, l, c, _ev(), 1.0, [1.0], 5, ZERO)["sim"]
    assert r["outcome"][0, 0] == OUT_TP and r["gross_r"][0, 0] == pytest.approx(1.0)
    r = chase_trades(o, h, l, c, _ev(), 1.0, [1.0], 5, Costs(0.001, 0.0002, 0.0, 0.0))["sim"]
    assert r["net_r"][0, 0] == pytest.approx((6.0 - 0.001 * 104.0 - 0.0002 * 110.0) / 6.0)  # taker entry, maker TP


def test_baseline_random_walk_win_rate():
    o, h, l, c = _rw(30000, seed=7)
    A = atr(h, l, c)
    ts = np.arange(14, len(c) - 80, 3)
    wins = []
    for d in (1.0, -1.0):
        s = baseline_trades(o, h, l, c, A, ts, np.full(len(ts), d), 0.75, [2.0], 72, ZERO)
        wins.append((s["outcome"][s["ok"], 0] == OUT_TP).mean())
    assert 0.30 <= float(np.mean(wins)) <= 0.37
