from __future__ import annotations

import numpy as np
import pandas as pd

from propformer.config import Config, MapConfig
from propformer.data import store
from propformer.features import market_map as mm
from propformer.features.engineering import compute_atr
from propformer.types import MarketPanel

ATR_P = 2
T0 = pd.Timestamp("2024-01-01", tz="UTC")


def mk_panel(o, h, l, c, v, tf="4h", symbols=("X",)):
    o, h, l, c, v = (np.asarray(x, float).reshape(len(o), -1) for x in (o, h, l, c, v))
    idx = pd.date_range(T0, periods=len(o), freq=pd.Timedelta(tf), tz="UTC")
    return MarketPanel(index=idx, symbols=list(symbols), timeframe=tf, open=o, high=h, low=l, close=c,
                       volume=v, funding=np.zeros_like(o))


def flat_panel(n=12, vol=1.0):
    """Flat 4h bars: close 100, range 99..101 -> ATR (period 2) == 2 from bar 2."""
    z = np.ones(n)
    return mk_panel(100 * z, 101 * z, 99 * z, 100 * z, vol * z)


def sparse_fine(main, bars, tf="30m"):
    """Fine panel over main's span; ``bars`` = {open_time: (low, high, vol)}; everything else NaN."""
    fd = pd.Timedelta(tf)
    idx = pd.date_range(main.index[0], main.index[-1] + main.bar_delta - fd, freq=fd)
    n = len(idx)
    arrs = {k: np.full((n, 1), np.nan) for k in ("open", "high", "low", "close", "volume")}
    for ts, (lo, hi, vol) in bars.items():
        i = idx.get_loc(ts)
        arrs["open"][i] = arrs["close"][i] = (lo + hi) / 2
        arrs["low"][i], arrs["high"][i], arrs["volume"][i] = lo, hi, vol
    return MarketPanel(index=idx, symbols=list(main.symbols), timeframe=tf, funding=np.zeros((n, 1)), **arrs)


def mcfg(**kw):
    base = dict(enabled=True, fine_timeframe="30m", bins=10, span_atr=5.0, windows=["4h"], tpo_window=None,
                structure_ks=[], level_decay_bars=60, max_levels=20)
    base.update(kw)
    return MapConfig(**base)


def vp_value(share, bins):
    return np.log1p(bins * np.asarray(share))


# ------------------------------------------------------------------ names
def test_channel_names_and_order():
    m = MapConfig(windows=["4h", "1d"], tpo_window="7d")
    assert mm.map_channel_names(m) == ["vp_4h", "vp_1d", "tpo_7d", "res_unbroken", "sup_unbroken",
                                       "flip_support", "flip_resistance"]
    m2 = MapConfig(windows=["4h"], tpo_window=None)
    assert mm.map_channel_names(m2) == ["vp_4h", "res_unbroken", "sup_unbroken", "flip_support",
                                        "flip_resistance"]


# ------------------------------------------------------------------ volume profile exactness
def test_bin_shares_known_bar_main_only():
    p = flat_panel(8)
    # last bar: close 100, high 105, low 99, volume 6 -> TR 6, ATR_t = (2 + 6) / 2 = 4
    p.high[7], p.low[7] = 105, 99
    p.volume[7] = 6
    m = mcfg()
    M, ok = mm.build_market_map(p, None, m, ATR_P)
    assert M.shape == (8, 1, 10, 5) and M.dtype == np.float16
    assert ok[7, 0] and not ok[0, 0] and not ok[1, 0]  # ATR needs 2 TRs (bar 0 TR is NaN) -> ok from bar 2
    assert abs(compute_atr(p, ATR_P)[7, 0] - 4.0) < 1e-12
    # edges 80,84,...,120: bar [99,105] -> [96,100)=1, [100,104)=4, [104,108)=1 of 6
    share = np.zeros(10)
    share[4], share[5], share[6] = 1 / 6, 4 / 6, 1 / 6
    np.testing.assert_allclose(M[7, 0, :, 0].astype(float), vp_value(share, 10), atol=2e-3)


def test_overflow_goes_to_edge_bins_and_tpo_counts():
    p = flat_panel(8)
    t = 7
    ct = p.index[t] + p.bar_delta
    # fine bar spans [80, 100], edges are 90..110 (ATR 2, span 5) -> half of it overflows into bin 0
    fine = sparse_fine(p, {ct - pd.Timedelta("30m"): (80.0, 100.0, 4.0),
                           ct - pd.Timedelta("1h"): (150.0, 150.0, 1.0),  # single price above the top edge
                           ct - pd.Timedelta("90m"): (100.0, 100.0, 1.0)})  # single-price bar -> one bin
    m = mcfg(tpo_window="4h")
    M, ok = mm.build_market_map(p, fine, m, ATR_P)
    assert ok[t, 0]
    vol = np.zeros(10)
    vol[0] += 2.0  # 10 of 20 units below 90
    vol[:5] += 0.4  # 5 bins of [90,100) x 2 units x 0.2 = 0.4 each
    vol[9] += 1.0  # 150 above the top edge -> outermost bin
    vol[5] += 1.0  # price 100 is the lower edge of bin 5
    np.testing.assert_allclose(M[t, 0, :, 0].astype(float), vp_value(vol / vol.sum(), 10), atol=2e-3)
    # TPO: each bar weight 1; bar1 spread 0.5 into bin0 + 0.1 in each of bins 0-4 -> 0.6, 0.1x4 ; others single bins
    cnt = np.zeros(10)
    cnt[0] += 0.5
    cnt[:5] += 0.1
    cnt[9] += 1
    cnt[5] += 1
    np.testing.assert_allclose(M[t, 0, :, 1].astype(float), vp_value(cnt / 3.0, 10), atol=2e-3)


def test_window_selection_uses_only_closed_fine_bars():
    p = flat_panel(8)
    t = 5
    ct = p.index[t] + p.bar_delta
    h = pd.Timedelta("30m")
    bars = {
        ct - pd.Timedelta("4h") - h: (91.0, 91.5, 100.0),  # closes exactly at ct-4h: outside (ct-w, ct]
        ct - pd.Timedelta("4h"): (95.0, 95.5, 1.0),        # closes at ct-3.5h: inside
        ct - h: (105.0, 105.5, 1.0),                        # closes at ct: inside
        ct: (108.0, 108.5, 100.0),                          # still open at ct: excluded
    }
    fine = sparse_fine(p, bars)
    M, _ = mm.build_market_map(p, fine, mcfg(), ATR_P)
    row = M[t, 0, :, 0].astype(float)
    # bins of width 2 over [90,110]: 95.x -> bin 2, 105.x -> bin 7
    exp = np.zeros(10)
    exp[2], exp[7] = 0.5, 0.5
    np.testing.assert_allclose(row, vp_value(exp, 10), atol=2e-3)
    M2, _ = mm.build_market_map(p, fine, mcfg(), ATR_P)
    # the bar opening at ct is visible one main bar later (t+1) where it closes inside the window
    r1 = M2[t + 1, 0, :, 0].astype(float)
    assert r1[9 - 1] > 0 or r1[9] > 0 or r1.sum() > 0


# ------------------------------------------------------------------ brute force reference + fallback
def _rand_panels(n_main=80, seed=0, a=2):
    rng = np.random.default_rng(seed)
    per = 8
    nf = n_main * per
    fc = 100 + np.cumsum(rng.normal(0, 0.6, (nf, a)), axis=0)
    fo = np.vstack([fc[:1], fc[:-1]])
    fh = np.maximum(fo, fc) + rng.uniform(0, 0.5, (nf, a))
    fl = np.minimum(fo, fc) - rng.uniform(0, 0.5, (nf, a))
    fh[::17] = fl[::17] = fc[::17]  # zero-range fine bars
    fv = rng.uniform(1, 10, (nf, a))
    fidx = pd.date_range(T0, periods=nf, freq="30min", tz="UTC")
    fine = MarketPanel(index=fidx, symbols=["A", "B"][:a], timeframe="30m", open=fo, high=fh, low=fl, close=fc,
                       volume=fv, funding=np.zeros((nf, a)))
    sh = lambda x, f: f(x.reshape(n_main, per, a), axis=1)  # noqa: E731
    mo, mc = fo.reshape(n_main, per, a)[:, 0], fc.reshape(n_main, per, a)[:, -1]
    main = MarketPanel(index=pd.date_range(T0, periods=n_main, freq="4h", tz="UTC"), symbols=["A", "B"][:a],
                       timeframe="4h", open=mo, high=sh(fh, np.max), low=sh(fl, np.min), close=mc,
                       volume=sh(fv, np.sum), funding=np.zeros((n_main, a)))
    return main, fine


def _ref_profile(low, high, vol, c, atr, bins, span):
    edges = c + np.linspace(-span, span, bins + 1) * atr
    out = np.zeros(bins)
    for lo, hi, v in zip(low, high, vol):
        if hi <= lo:
            j = min(max(np.searchsorted(edges, lo, side="right") - 1, 0), bins - 1)
            out[j] += v
            continue
        for j in range(bins):
            a = edges[j] if j > 0 else -np.inf
            b = edges[j + 1] if j < bins - 1 else np.inf
            out[j] += v * max(0.0, min(hi, b) - max(lo, a)) / (hi - lo)
    return np.log1p(bins * out / out.sum())


def test_matches_bruteforce_reference():
    main, fine = _rand_panels()
    m = mcfg(bins=12, span_atr=4.0, windows=["4h", "1d"], tpo_window="1d")
    M, ok = mm.build_market_map(main, fine, m, 3)
    atr = compute_atr(main, 3)
    fd = fine.bar_delta
    for t in (30, 55, 79):
        for a in range(2):
            assert ok[t, a]
            ct = main.index[t] + main.bar_delta
            for ch, (w, use_vol) in enumerate([("4h", True), ("1d", True), ("1d", False)]):
                closes = fine.index + fd
                sel = (closes > ct - pd.Timedelta(w.upper() if w.endswith("d") else w)) & (closes <= ct)
                v = fine.volume[sel, a] if use_vol else np.ones(sel.sum())
                ref = _ref_profile(fine.low[sel, a], fine.high[sel, a], v, main.close[t, a], atr[t, a], 12, 4.0)
                np.testing.assert_allclose(M[t, a, :, ch].astype(float), ref, atol=3e-3)


def test_fallback_without_fine_equals_main_as_fine():
    main, _ = _rand_panels(n_main=70)
    m = mcfg(bins=10, windows=["4h", "1d", "7d"], tpo_window="7d", structure_ks=[2])
    M0, ok0 = mm.build_market_map(main, None, m, 3)
    M1, ok1 = mm.build_market_map(main, main, m, 3)  # "fine" bars identical to main bars
    assert np.array_equal(M0, M1) and np.array_equal(ok0, ok1)
    assert ok0[-1].all() and not ok0[5].any()  # 7d = 42 bars of coverage needed
    assert np.isfinite(M0.astype(float)).all()
    # t_indices subset reproduces the same rows
    ti = np.array([10, 50, 69])
    Ms, oks = mm.build_market_map(main, None, m, 3, t_indices=ti)
    assert np.array_equal(Ms, M0[ti]) and np.array_equal(oks, ok0[ti])


# ------------------------------------------------------------------ causality
def test_causality_future_bars_do_not_change_map():
    main, fine = _rand_panels(n_main=90, seed=3)
    m = mcfg(bins=10, windows=["4h", "1d"], tpo_window="1d", structure_ks=[2, 4])
    t0 = 60
    M, ok = mm.build_market_map(main, fine, m, 3)
    ct0 = main.index[t0] + main.bar_delta
    rng = np.random.default_rng(1)
    main2 = main.iloc(slice(0, main.T))
    fine2 = fine.iloc(slice(0, fine.T))
    for p, first in ((main2, t0 + 1), (fine2, int(fine.index.searchsorted(ct0)))):
        for f in ("open", "high", "low", "close", "volume"):
            arr = getattr(p, f).copy()
            arr[first:] *= rng.uniform(0.5, 2.0, arr[first:].shape)
            setattr(p, f, arr)
        p.high[first:] = np.maximum(p.high[first:], p.low[first:])
    M2, ok2 = mm.build_market_map(main2, fine2, m, 3)
    assert np.array_equal(M[: t0 + 1], M2[: t0 + 1]) and np.array_equal(ok[: t0 + 1], ok2[: t0 + 1])
    assert not np.array_equal(M[t0 + 1:], M2[t0 + 1:])


# ------------------------------------------------------------------ structure
def test_swing_high_confirmation_decay_and_flip():
    n = 16
    p = flat_panel(n)
    p.high[5] = 103.0  # pivot high at bar 5; k=2 -> confirmed at bar 7
    p.close[10], p.high[10] = 104.0, 104.5  # closes above 103 at bar 10 -> broken
    m = mcfg(structure_ks=[2], span_atr=5.0, level_decay_bars=10)
    M, ok = mm.build_market_map(p, None, m, ATR_P)
    names = mm.map_channel_names(m)
    res, sup, fs, fr = (names.index(x) for x in mm.STRUCT_CHANNELS)
    atr = compute_atr(p, ATR_P)[:, 0]

    def bin_of(t, price):
        c, span = p.close[t, 0], 5.0 * atr[t]
        return int(np.floor((price - (c - span)) / (2 * span) * 10))

    for t in (4, 5, 6):
        assert M[t, 0, :, res].sum() == 0
    for t in (7, 8, 9):
        row = M[t, 0, :, res].astype(float)
        b = bin_of(t, 103.0)
        assert 0 <= b < 10
        assert abs(row[b] - np.exp(-(t - 7) / 10)) < 2e-3
        assert np.delete(row, b).sum() == 0
        assert M[t, 0, :, fs].sum() == 0
    assert M[10, 0, :, res].sum() == 0
    for t in (10, 11, 12):
        row = M[t, 0, :, fs].astype(float)
        b = bin_of(t, 103.0)
        assert abs(row[b] - np.exp(-(t - 10) / 10)) < 2e-3
        assert np.delete(row, b).sum() == 0
    assert M[:, 0, :, sup].sum() == 0 and M[:, 0, :, fr].sum() == 0


def test_swing_low_mirror():
    p = flat_panel(16)
    p.low[5] = 97.0
    p.close[10], p.low[10] = 96.0, 95.5
    m = mcfg(structure_ks=[2], level_decay_bars=10)
    M, _ = mm.build_market_map(p, None, m, ATR_P)
    names = mm.map_channel_names(m)
    sup, fr = names.index("sup_unbroken"), names.index("flip_resistance")
    assert M[6, 0, :, sup].sum() == 0 and M[7, 0, :, sup].sum() > 0 and M[9, 0, :, sup].sum() > 0
    assert M[10, 0, :, sup].sum() == 0 and M[10, 0, :, fr].sum() > 0


# ------------------------------------------------------------------ cache
def _cfg(tmp_path, **kw):
    cfg = Config()
    cfg.data.data_dir = str(tmp_path)
    cfg.labels.atr_period = 3
    cfg.market_map = mcfg(bins=8, windows=["4h", "1d"], tpo_window="1d", structure_ks=[2], **kw)
    return cfg


def test_cache_round_trip(tmp_path, monkeypatch):
    main, fine = _rand_panels(n_main=40)
    cfg = _cfg(tmp_path)
    M, ok = mm.build_market_map_cached(cfg, main, fine)
    files = list((tmp_path / "cache").glob("map_*.npz"))
    assert len(files) == 1
    monkeypatch.setattr(mm, "build_market_map", lambda *a, **k: (_ for _ in ()).throw(AssertionError("rebuilt")))
    M2, ok2 = mm.build_market_map_cached(cfg, main, fine)
    assert M2.dtype == np.float16 and np.array_equal(M, M2) and np.array_equal(ok, ok2)
    # a different map config is a different cache entry
    cfg.market_map = cfg.market_map.model_copy(update={"bins": 9})
    monkeypatch.undo()
    mm.build_market_map_cached(cfg, main, fine)
    assert len(list((tmp_path / "cache").glob("map_*.npz"))) == 2


def test_cache_unwritable_still_returns(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    main, fine = _rand_panels(n_main=30)
    cfg = _cfg(blocker)  # data_dir is a file -> cache dir cannot be created
    M, ok = mm.build_market_map_cached(cfg, main, fine)
    assert M.shape == (30, 2, 8, 7)
    assert ok.dtype == bool


# ------------------------------------------------------------------ store
def test_fine_panel_none_for_synthetic_and_missing(tmp_path):
    cfg = Config()
    cfg.data.source = "synthetic"
    assert store.load_fine_panel(cfg) is None
    cfg2 = Config()
    cfg2.data.data_dir = str(tmp_path)
    cfg2.market_map.enabled = True
    assert store.load_fine_panel(cfg2) is None
