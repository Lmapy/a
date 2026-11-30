from __future__ import annotations

import numpy as np
import pandas as pd

from propformer.config import Config
from propformer.research import map_study as ms


def va(profile, frac=0.7, pos=None):
    return ms.value_area(np.asarray([profile], float), frac, pos)


def test_value_area_grows_toward_larger_neighbour():
    # POC at bin 3 (10); neighbours 2 (4) and 4 (6): add 4 first, then 2 (4) vs 5 (1) -> 2
    p = [1, 1, 4, 10, 6, 1, 0, 0]  # total 23, 70% = 16.1: 10 -> 16 (bin4) -> 20 (bin2)
    poc, lo, hi, cat, valid = va(p)
    assert (poc[0], lo[0], hi[0]) == (3, 2, 4) and valid[0]
    # exactly 70% reached stops growth: 10 + 6 = 16 of 22.857 is < 70%; make target met after one step
    poc, lo, hi, _, _ = va([0, 0, 3, 7, 0, 0, 0, 0], frac=0.7)
    assert (lo[0], hi[0]) == (3, 3)  # POC alone holds 70%


def test_value_area_tie_goes_up_and_edges():
    poc, lo, hi, _, _ = va([0, 5, 10, 5, 0, 0])
    assert (lo[0], hi[0]) == (2, 3)  # 10 + upper tie (5) = 15 >= 14 (70% of 20): the upper bin wins the tie
    # POC at the left edge: only the right neighbour can be added
    poc, lo, hi, _, _ = va([10, 4, 3, 2, 1, 0])
    assert (poc[0], lo[0]) == (0, 0) and hi[0] >= 1
    # POC at the right edge
    poc, lo, hi, _, _ = va([0, 1, 2, 3, 4, 10])
    assert (poc[0], hi[0]) == (5, 5) and lo[0] <= 4
    # empty profile invalid
    assert not va([0, 0, 0, 0])[4][0]


def test_value_area_position_categories():
    p = [0, 0, 1, 1, 10, 1, 1, 0]  # POC 4 holds 10 of 14 (>= 70%): the value area is the POC bin alone
    cats = [int(va(p, pos=x)[3][0]) for x in (0.5, 3.9, 4.6, 7.5)]
    assert ms.VA_CATS[cats[0]] == "below_VAL"
    # POC alone is the value area (lo=hi=4): pos < 4 below, < 4.5 VAL_to_POC, < 5 POC_to_VAH, else above
    assert [int(va(p, pos=x)[3][0]) for x in (3.9, 4.2, 4.7, 5.5)] == [0, 1, 2, 3]
    # default position = window centre (bins / 2)
    assert int(va([0, 0, 0, 0, 10, 0, 0, 0])[3][0]) == 1  # centre 4.0 is not below lo=4 and < 4.5 -> VAL_to_POC


def test_share_inversion_round_trip():
    bins = 48
    share = np.array([0.0, 0.001, 0.02, 0.1, 0.39])
    x = np.log1p(bins * share).astype(np.float16).astype(np.float32)  # the stored encoding
    assert np.allclose(ms.invert_shares(x, bins), share, rtol=2e-3, atol=2e-4)
    assert (ms.invert_shares(np.array([-1.0]), bins) == 0).all()


def test_cluster_t_toy():
    # four months with level shifts, category effect ~ +1 (p = 0.5 -> diff vs unconditional ~ 0.5)
    g = np.repeat([0, 1, 2, 3], 10)
    d = np.tile([True, False], 20)
    y = d * 1.0 + np.repeat([0.0, 5.0, -3.0, 2.0], 10) + np.random.default_rng(1).normal(size=40) * 0.5
    n, mc, ma, diff, t = ms.cluster_stats(y, d, g)
    assert n == 20 and np.isclose(diff, mc - ma) and abs(diff - 0.5) < 0.5
    # hand check of the CR1 variance
    e = y - np.where(d, mc, y[~d].mean())
    N, nc = 40, 20
    s0 = np.array([e[g == k].sum() for k in range(4)])
    s1 = np.array([(e * d)[g == k].sum() for k in range(4)])
    sc = (-nc * s0 + N * s1) / (nc * (N - nc))
    se = np.sqrt(4 / 3 * (sc ** 2).sum())
    assert np.isclose(t, (mc - y[~d].mean()) / se)
    # pure noise across months: random category -> |t| small; clustered noise gives larger SE than iid
    rng = np.random.default_rng(0)
    yy = np.repeat(rng.normal(size=24), 50) + 0.01 * rng.normal(size=1200)
    dd = rng.random(1200) < 0.5
    gg = np.repeat(np.arange(24), 50)
    assert abs(ms.cluster_stats(yy, dd, gg)[4]) < 4
    assert np.isnan(ms.cluster_stats(yy, np.zeros(1200, bool), gg)[4])
    # NaN outcomes are dropped
    y2 = y.copy()
    y2[0] = np.nan
    assert ms.cluster_stats(y2, d, g)[0] == 19


def test_smoke_run(tmp_path):
    cfg = Config()
    cfg.data.source, cfg.data.timeframe, cfg.data.symbols = "synthetic", "4h", ["AAA", "BBB", "CCC"]
    cfg.data.synthetic_bars, cfg.data.start, cfg.data.data_dir = 1500, "2023-01-01", str(tmp_path)
    cfg.market_map.enabled = cfg.market_map.forecast = True
    cfg.labels.horizon_bars = 10
    out = tmp_path / "map"
    res = ms.run_map_study(cfg, split="2023-07-01", out_dir=str(out))
    assert (out / "summary.md").exists() and (out / "stats.csv").exists()
    for f in ("walls", "pockets", "magnet", "value_area"):
        assert (out / f"{f}.png").stat().st_size > 0
    txt = (out / "summary.md").read_text()
    assert "Bottom line" in txt and "Unconditional base rates" in txt
    st = res["stats"]
    rates = st[st.outcome.str.startswith(("up_", "dn_", "long_tp", "long_sl")) & st["mean"].notna()]
    assert ((rates["mean"] >= 0) & (rates["mean"] <= 1)).all()
    assert set(st.period) == {"DEV", "VAL"}


def test_holdout_guard(tmp_path):
    import pytest
    cfg = Config()
    cfg.data.source, cfg.data.end = "binance_vision", "2026-07-01"
    with pytest.raises(ValueError):
        ms.run_map_study(cfg, out_dir=str(tmp_path))
