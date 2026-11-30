"""Volume-profile study: profile maths, shape classification, causality, strategy paths, random-walk benchmark."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from propformer.research.retest import Costs
from propformer.research.volume_profile import Profile, Shape, build_profile, shape, thin_zones
from propformer.research.vp_strategies import day_trades
from propformer.research.vp_study import BPD, day_levels, segment_days

ZERO = Costs(0.0, 0.0, 0.0, 0.0)


# ----------------------------------------------------------------------------- profile
def test_profile_split_poc_value_area():
    l = np.array([0.0, 4.0, 2.0])
    h = np.array([10.0, 6.0, 4.0])
    v = np.array([100.0, 100.0, 30.0])
    pr = build_profile(l, h, l, v, 0, 3, n_bins=10)
    # bar0 -> 10 per bin; bar1 -> 50 on bins 4,5; bar2 -> 15 on bins 2,3
    expect = np.array([10, 10, 25, 25, 60, 60, 10, 10, 10, 10], float)
    assert np.allclose(pr.vol, expect)
    assert pr.poc == pytest.approx(4.5)
    assert np.allclose(pr.centers[:3], [0.5, 1.5, 2.5])
    # 70% of 230 = 161: bins 4,5 (120) + bin3 (145) + bin2 (170) -> bins 2..5
    assert pr.val == pytest.approx(2.0) and pr.vah == pytest.approx(6.0)
    assert pr.vol.sum() == pytest.approx(230.0)


def test_profile_uses_only_requested_bars():
    rng = np.random.default_rng(0)
    h = 100 + rng.random(20) * 5
    l = h - rng.random(20)
    v = rng.random(20) + 1
    a = build_profile(l, h, l, v, 5, 12)
    h2, l2, v2 = h.copy(), l.copy(), v.copy()
    h2[12:] += 50
    l2[:5] -= 30
    v2[12:] *= 9
    b = build_profile(l2, h2, l2, v2, 5, 12)
    assert np.allclose(a.vol, b.vol) and a.poc == b.poc and a.vah == b.vah and a.val == b.val


# ----------------------------------------------------------------------------- shape
def _prof(vol, lo=0.0, hi=None):
    vol = np.asarray(vol, float)
    n = len(vol)
    hi = float(n) if hi is None else hi
    edges = np.linspace(lo, hi, n + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    p = int(np.argmax(vol))
    return Profile(edges, centers, vol, float(centers[p]), float(edges[-1]), float(edges[0]), lo, hi)


def _gauss(n, mu, sd):
    x = np.arange(n)
    return np.exp(-0.5 * ((x - mu) / sd) ** 2) + 0.01


def test_shape_p_b_d():
    assert shape(_prof(_gauss(50, 40, 4))).kind == "P"
    assert shape(_prof(_gauss(50, 8, 4))).kind == "b"
    assert shape(_prof(_gauss(50, 25, 5))).kind == "D"


def test_shape_double_distribution_lvn():
    vol = _gauss(50, 12, 3) + _gauss(50, 38, 3)
    pr = _prof(vol)
    s = shape(pr)
    assert s.kind == "DD"
    assert s.hvn1 == pytest.approx(pr.centers[38], abs=1.5)
    assert s.hvn2 == pytest.approx(pr.centers[12], abs=1.5)
    assert s.lvn == pytest.approx(pr.centers[25], abs=2.0)
    assert s.hvn2 < s.lvn < s.hvn1
    # two close peaks (< 20% of bins apart) are not a double distribution
    assert shape(_prof(_gauss(50, 22, 2) + _gauss(50, 28, 2))).kind != "DD"


def test_thin_zones():
    vol = np.full(50, 10.0)
    vol[10:20] = 0.5   # 10 bins = 20% -> thin zone
    vol[30:34] = 0.5   # 4 bins = 8% -> too short
    zs = thin_zones(_prof(vol))
    assert zs == [(10.0, 20.0)]


# ----------------------------------------------------------------------------- causality
def _seg(n_days=6, seed=1):
    rng = np.random.default_rng(seed)
    n = n_days * BPD
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, n)))
    o = np.concatenate([[100.0], c[:-1]])
    h = np.maximum(o, c) * (1 + rng.random(n) * 0.002)
    l = np.minimum(o, c) * (1 - rng.random(n) * 0.002)
    v = rng.random(n) + 0.5
    t = pd.date_range("2022-01-01", periods=n, freq="30min", tz="UTC")
    return dict(sym="X", o=o, h=h, l=l, c=c, v=v, times=t)


@pytest.mark.parametrize("variant,npri", [("SESSION", 48), ("ROLL3D", 144)])
def test_causality_profile_and_levels(variant, npri):
    a = _seg()
    D = 4
    s = D * BPD
    pr0, sh0 = day_levels(a["o"], a["h"], a["l"], a["v"], s, npri)
    b = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in a.items()}
    for k in ("o", "h", "l", "c", "v"):
        b[k][s:] = b[k][s:] * 3.7 + 11
    pr1, sh1 = day_levels(b["o"], b["h"], b["l"], b["v"], s, npri)
    assert pr0.poc == pr1.poc and pr0.vah == pr1.vah and pr0.val == pr1.val and np.array_equal(pr0.vol, pr1.vol)
    assert sh0.kind == sh1.kind and sh0.thin == sh1.thin
    # and the full per-day pipeline: trades of days before D are unchanged
    ta = {d: tr for d, _, _, tr in segment_days(a, variant, ZERO)}
    tb = {d: tr for d, _, _, tr in segment_days(b, variant, ZERO)}
    for d in ta:
        if d < pd.Timestamp("2022-01-01", tz="UTC") + pd.Timedelta(days=D):
            assert ta[d] == tb[d]


# ----------------------------------------------------------------------------- strategy paths
def _pr(val, vah, poc):
    e = np.linspace(val - 10, vah + 10, 51)
    return Profile(e, 0.5 * (e[:-1] + e[1:]), np.ones(50), poc, vah, val, val - 10, vah + 10)


def _day(bars):
    """bars: list of (o, h, l, c); pads to 12 bars flat at the last close."""
    b = list(bars)
    while len(b) < 12:
        c = b[-1][3]
        b.append((c, c + 0.1, c - 0.1, c))
    a = np.array(b, float)
    return a[:, 0], a[:, 1], a[:, 2], a[:, 3]


def _one(trs, strat, tn="T", direction="long"):
    m = [t for t in trs if t["strategy"] == strat and t["target_name"] == tn and t["direction"] == direction]
    assert len(m) == 1, (strat, tn, direction, m)
    return m[0]


def test_eighty_exact_tp_and_stop_first():
    pr, sh = _pr(100, 110, 105), Shape("D")
    base = [(95, 96, 94, 95), (95, 98, 94.5, 99), (99, 102, 98.5, 101), (101, 103, 100.5, 102)]
    t = _one(day_trades(*_day(base + [(102, 111, 101, 110)]), pr, sh, ZERO), "EIGHTY")
    assert t["entry"] == 102 and t["stop"] == pytest.approx(93.0) and t["target"] == 110
    assert t["outcome"] == "tp" and t["j"] == 3 and t["bars_held"] == 1
    assert t["gross_r"] == pytest.approx(8 / 9) and t["k"] == pytest.approx(8 / 9)
    assert t["reached_target_eod"] is True
    # same bar touches target and stop -> stop first
    t = _one(day_trades(*_day(base + [(102, 111, 92, 100)]), pr, sh, ZERO), "EIGHTY")
    assert t["outcome"] == "sl" and t["gross_r"] == pytest.approx(-1.0)
    # never hits either -> EOD at last close; target not reached
    t = _one(day_trades(*_day(base), pr, sh, ZERO), "EIGHTY")
    assert t["outcome"] == "eod" and t["gross_r"] == pytest.approx((102 - 102) / 9) and not t["reached_target_eod"]


def test_eighty_short_mirror_and_gap_stop():
    pr, sh = _pr(100, 110, 105), Shape("D")
    # short: opens above VAH=110, two closes inside, target = VAL = 100
    bars = [(115, 116, 114, 115), (115, 116, 111, 112), (112, 112, 108, 109), (109, 110, 107, 108),
            (108, 108.5, 99, 100)]
    t = _one(day_trades(*_day(bars), pr, sh, ZERO), "EIGHTY", direction="short")
    assert t["entry"] == 108 and t["stop"] == pytest.approx(117.0) and t["target"] == 100
    assert t["outcome"] == "tp" and t["gross_r"] == pytest.approx(8 / 9)
    # long, gap through the stop: exit at the gap open (worse than the stop)
    base = [(95, 96, 94, 95), (95, 98, 94.5, 99), (99, 102, 98.5, 101), (101, 103, 100.5, 102),
            (90, 91, 89, 90)]
    t = _one(day_trades(*_day(base), pr, sh, ZERO), "EIGHTY")
    assert t["outcome"] == "sl" and t["gross_r"] == pytest.approx((90 - 102) / 9)


def test_d_range_two_targets():
    pr, sh = _pr(100, 110, 105), Shape("D")
    bars = [(103, 104, 99, 99.5), (99.5, 102, 100, 101), (101, 106, 100, 105), (105, 111, 104, 110)]
    trs = day_trades(*_day(bars), pr, sh, ZERO)
    t1, t2 = _one(trs, "D_RANGE", "T1"), _one(trs, "D_RANGE", "T2")
    assert t1["entry"] == 101 and t1["stop"] == pytest.approx(98.0) and t1["target"] == 105
    assert t1["outcome"] == "tp" and t1["gross_r"] == pytest.approx(4 / 3)
    assert t2["target"] == 110 and t2["outcome"] == "tp" and t2["gross_r"] == pytest.approx(3.0)
    # not on non-D profiles
    assert not [t for t in day_trades(*_day(bars), pr, Shape("P"), ZERO) if t["strategy"] == "D_RANGE"]


def _dd():
    return Shape("DD", hvn1=120.0, hvn2=80.0, lvn=100.0)


LVN_BARS = [(98, 99.5, 97, 99), (99, 101.5, 98.5, 101), (101, 103, 100.5, 102), (103, 104, 99.5, 101)]


def test_lvn_retest_limit_fill_and_exits():
    pr = _pr(90, 110, 100)
    # fill bar 3 at min(open=103, limit=100)=100; stop 90, target 120, k=2; no target on the fill bar
    trs = day_trades(*_day(LVN_BARS + [(101, 121, 105, 120)]), pr, _dd(), ZERO)
    t = _one(trs, "LVN_RETEST")
    assert t["entry"] == 100 and t["stop"] == pytest.approx(90.0) and t["target"] == 120 and t["j"] == 3
    assert t["k"] == pytest.approx(2.0) and t["outcome"] == "tp" and t["gross_r"] == pytest.approx(2.0)
    t = _one(day_trades(*_day(LVN_BARS + [(101, 121, 89, 100)]), pr, _dd(), ZERO), "LVN_RETEST")
    assert t["outcome"] == "sl" and t["gross_r"] == pytest.approx(-1.0)
    t = _one(day_trades(*_day(LVN_BARS + [(101, 103, 99, 105)]), pr, _dd(), ZERO), "LVN_RETEST")
    assert t["outcome"] == "eod" and t["gross_r"] == pytest.approx(0.5)
    # fill bar high above target must not count as a target hit
    bars = LVN_BARS[:3] + [(103, 125, 99.5, 101)]
    t = _one(day_trades(*_day(bars), pr, _dd(), ZERO), "LVN_RETEST")
    assert t["outcome"] == "eod"


def test_lvn_retest_short_mirror_and_costs():
    # mirror prices p -> 200 - p: profile val/vah/poc, hvns, lvn mirror too
    pr = _pr(90, 110, 100)
    sh = Shape("DD", hvn1=120.0, hvn2=80.0, lvn=100.0)
    bars = [(200 - o, 200 - l, 200 - h, 200 - c) for o, h, l, c in LVN_BARS + [(101, 121, 105, 120)]]
    t = _one(day_trades(*_day(bars), pr, sh, ZERO), "LVN_RETEST", direction="short")
    assert t["entry"] == 100 and t["stop"] == pytest.approx(110.0) and t["target"] == 80
    assert t["outcome"] == "tp" and t["gross_r"] == pytest.approx(2.0)
    c = Costs()
    t = _one(day_trades(*_day(LVN_BARS + [(101, 121, 105, 120)]), pr, _dd(), c), "LVN_RETEST")
    assert t["net_r"] < t["gross_r"]
    assert t["net_r"] == pytest.approx((20 - 0.0002 * 100 - 0.0002 * 120) / 10)


def test_other_strategies_trigger():
    pr = _pr(100, 110, 105)
    # D_BREAKOUT: close > VAH, then low <= VAH + 0.05h = 110.5 -> limit fill; stop = 110-2.5; target = 120
    bars = [(105, 111.5, 105, 111), (111, 112, 111, 111.5), (111.5, 112, 110.2, 111), (111, 121, 111, 120)]
    t = _one(day_trades(*_day(bars), pr, Shape("D"), ZERO), "D_BREAKOUT")
    assert t["entry"] == 110.5 and t["stop"] == pytest.approx(107.5) and t["target"] == 120 and t["outcome"] == "tp"
    # P_SHAPE: high above POC, then low touches the POC from above; stop POC-0.5h, target POC+h
    bars = [(106, 108, 106, 107), (107, 108, 104.5, 106), (106, 116, 106, 115)]
    t = _one(day_trades(*_day(bars), pr, Shape("P"), ZERO), "P_SHAPE")
    assert t["entry"] == 105 and t["stop"] == pytest.approx(100.0) and t["target"] == 115 and t["outcome"] == "tp"
    # B_SHAPE mirrors it as a short on a b profile
    bars = [(200 - o, 200 - l, 200 - h, 200 - c) for o, h, l, c in bars]
    pr2 = _pr(90, 100, 95)
    t = _one(day_trades(*_day(bars), pr2, Shape("b"), ZERO), "B_SHAPE", direction="short")
    assert t["direction"] == "short" and t["entry"] == 95 and t["target"] == 85
    # LVN_REJECT: above LVN, low <= LVN, close back above; stop = low - 0.1 sep; target HVN1
    pr3 = _pr(90, 110, 100)
    bars = [(103, 104, 102, 103), (103, 103.5, 99, 101), (101, 121, 100.5, 120)]
    t = _one(day_trades(*_day(bars), pr3, _dd(), ZERO), "LVN_REJECT")
    assert t["entry"] == 101 and t["stop"] == pytest.approx(99 - 4.0) and t["target"] == 120 and t["outcome"] == "tp"
    # HVN_ROTATE: low <= HVN2 + 0.05 sep = 82, close above HVN2 -> target HVN1
    bars = [(85, 86, 81, 83), (83, 125, 82, 121)]
    t = _one(day_trades(*_day(bars), pr3, _dd(), ZERO), "HVN_ROTATE")
    assert t["entry"] == 83 and t["stop"] == pytest.approx(70.0) and t["target"] == 120 and t["outcome"] == "tp"
    # THIN: below the zone, then closes inside it; stop = zl - 0.25 w; target zh
    sh = Shape("D", thin=[(100.0, 108.0)])
    bars = [(95, 96, 94, 95), (95, 103, 95, 102), (102, 109, 101, 108.5)]
    t = _one(day_trades(*_day(bars), pr3, sh, ZERO), "THIN")
    assert t["entry"] == 102 and t["stop"] == pytest.approx(98.0) and t["target"] == 108 and t["outcome"] == "tp"


# ----------------------------------------------------------------------------- random-walk benchmark
def _rw_segment(n_days, seed, sub=8, sd=0.0006):
    rng = np.random.default_rng(seed)
    n = n_days * BPD
    steps = rng.normal(0, sd, (n, sub))
    lp = np.log(100.0) + np.cumsum(steps.reshape(-1)).reshape(n, sub)
    prev = np.concatenate([[np.log(100.0)], lp[:-1, -1]])
    path = np.exp(np.concatenate([prev[:, None], lp], 1))
    o, c = path[:, 0], path[:, -1]
    h, l = path.max(1), path.min(1)
    v = np.exp(rng.normal(0, 0.7, n))
    t = pd.date_range("2022-01-01", periods=n, freq="30min", tz="UTC")
    return dict(sym="X", o=o, h=h, l=l, c=c, v=v, times=t)


def test_random_walk_has_no_edge():
    rows = []
    for seed in range(4):
        a = _rw_segment(500, seed)
        for variant in ("SESSION", "ROLL3D"):
            for date, pr, shp, trs in segment_days(a, variant, ZERO):
                rows += [dict(t, variant=variant) for t in trs]
    df = pd.DataFrame(rows)
    checked = 0
    for (strat, tn), g in df.groupby(["strategy", "target_name"]):
        if len(g) < 400 or strat in ("P_SHAPE", "B_SHAPE"):
            continue
        exp_win = (1 / (1 + g.k)).mean()
        win = (g.outcome == "tp").mean()
        se = g.gross_r.std() / np.sqrt(len(g))
        # limit entries ignore the target on the fill bar (conservative by spec) so they carry a small negative bias
        tol = 0.15 if strat in ("LVN_RETEST", "D_BREAKOUT") else 0.05
        assert abs(g.gross_r.mean()) < max(tol, 3 * se), (strat, tn, g.gross_r.mean(), len(g))
        # end-of-day truncation can only remove wins; among trades decided by target/stop the win rate ~ 1/(1+k)
        dec = g[g.outcome != "eod"]
        assert win < exp_win + 0.04, (strat, tn, win, exp_win)
        assert abs((dec.outcome == "tp").mean() - (1 / (1 + dec.k)).mean()) < 0.08, (strat, tn)
        checked += 1
    assert checked >= 5
