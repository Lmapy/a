"""Forecast head: future-map targets, model/loss, walk-forward skill + importance, predictor, explain-map."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import torch

from propformer.config import Config, MapConfig
from propformer.features import future_map as fm
from propformer.features import market_map as mm
from propformer.features.engineering import compute_atr
from propformer.model import PropFormer, build_model
from propformer.model.dataset import Fold, WindowDataset
from propformer.model.explain import explain_map
from propformer.model.predictor import Predictor
from propformer.model.train import (auc_score, compute_loss, prepare_all, run_walk_forward, save_members, train_final,
                                    train_one)
from propformer.types import MarketPanel

from test_market_map import ATR_P, T0, flat_panel, mcfg, mk_panel, sparse_fine
from test_model import rand_data, small_cfg

H = 3
BINS = 10  # mcfg(): bins=10, span 5 ATR -> one bin per ATR


def full_fine(main, over=None, lo=99.0, hi=101.0):
    """Fine panel covering every 30m slot of ``main`` with flat [lo, hi] bars; ``over`` {i: (lo, hi)}."""
    fd = pd.Timedelta("30m")
    idx = pd.date_range(main.index[0], main.index[-1] + main.bar_delta - fd, freq=fd)
    over = over or {}
    return sparse_fine(main, {ts: (*over.get(i, (lo, hi)), 1.0) for i, ts in enumerate(idx)})


def hand_panel():
    """Flat 4h bars (ATR 2 from bar 2) except the future of bar 3: bars 4..6."""
    n = 14
    z = np.ones(n)
    o, h, l, c = 100 * z, 101 * z, 99 * z, 100 * z
    h[4], l[4] = 104.0, 99.0
    h[5], l[5] = 102.0, 97.0
    h[6], l[6] = 101.0, 98.0
    return mk_panel(o, h, l, c, z)


# ------------------------------------------------------------------------------------------ targets
def test_reach_and_occupancy_exact():
    main = hand_panel()
    # fine bars 32..55 (open 16h..27.5h) are the future window of bar 3 (close 16h .. close of bar 6 = 28h)
    fine = full_fine(main, {40: (80.0, 82.0), 41: (118.0, 120.0)})
    out = fm.build_future_targets(main, fine, mcfg(), ATR_P, H)
    atr = compute_atr(main, ATR_P)
    assert atr[3, 0] == pytest.approx(2.0)
    assert out["reach_up"].dtype == out["reach_dn"].dtype == np.float32 and out["occ"].dtype == np.float16
    assert out["occ"].shape == (14, 1, BINS + 2)
    assert out["reach_up"][3, 0] == pytest.approx((104 - 100) / 2) and out["reach_dn"][3, 0] == pytest.approx(1.5)
    assert out["ok"][3, 0]
    occ = out["occ"][3, 0].astype(np.float64)
    assert occ.sum() == pytest.approx(1.0, abs=2e-3)
    assert occ[0] == pytest.approx(1 / 24, abs=1e-3) and occ[-1] == pytest.approx(1 / 24, abs=1e-3)  # overflow
    # flat [99, 101] bars = [-0.5, 0.5] ATR: half in bin 4 (slot 5), half in bin 5 (slot 6)
    assert occ[5] == pytest.approx(11 / 24, abs=1e-3) and occ[6] == pytest.approx(11 / 24, abs=1e-3)
    assert occ[1:5].sum() == pytest.approx(0, abs=1e-6)
    # a later bar whose window has only the flat fine bars: no overflow
    assert out["occ"][5, 0, 0] == 0 and out["occ"][5, 0, -1] == 0 and out["ok"][5, 0]


def test_zero_range_fine_bar_goes_to_containing_bin():
    main = hand_panel()
    fine = full_fine(main, {i: (100.7, 100.7) for i in range(32, 56)})  # +0.35 ATR -> bin 5 -> slot 6
    out = fm.build_future_targets(main, fine, mcfg(), ATR_P, H)
    occ = out["occ"][3, 0].astype(np.float64)
    assert occ[6] == pytest.approx(1.0, abs=1e-3)


def test_last_h_bars_not_ok_and_missing_bars():
    main = hand_panel()
    fine = full_fine(main)
    out = fm.build_future_targets(main, fine, mcfg(), ATR_P, H)
    n = main.T
    assert not out["ok"][n - H:].any() and np.isnan(out["reach_up"][n - H:]).all()
    assert out["ok"][n - H - 1, 0] and not out["ok"][:ATR_P].any()  # no ATR yet at the start
    # a missing main bar in the future window kills the target; so do too few fine bars
    h2 = main.high.copy()
    h2[5, 0] = np.nan
    bad = MarketPanel(main.index, main.symbols, main.timeframe, main.open, h2, main.low, main.close, main.volume,
                      main.funding)
    assert not fm.build_future_targets(bad, fine, mcfg(), ATR_P, H)["ok"][3, 0]
    sparse = sparse_fine(main, {ts: (99.0, 101.0, 1.0) for ts in fine.index[::2]})  # 50% of the fine bars
    out2 = fm.build_future_targets(main, sparse, mcfg(), ATR_P, H)
    assert np.isfinite(out2["reach_up"][3, 0]) and not out2["ok"][3, 0]


def test_no_lookahead_and_no_dependence_on_far_future_or_past():
    main = hand_panel()
    fine = full_fine(main)
    base = fm.build_future_targets(main, fine, mcfg(), ATR_P, H)

    def perturbed(bar, fine_slots):
        h, l = main.high.copy(), main.low.copy()
        h[bar, 0] += 7.0
        l[bar, 0] -= 7.0
        p = MarketPanel(main.index, main.symbols, main.timeframe, main.open, h, l, main.close, main.volume,
                        main.funding)
        f = full_fine(main, {i: (60.0, 140.0) for i in fine_slots})
        return fm.build_future_targets(p, f, mcfg(), ATR_P, H)

    for bar, slots in ((0, range(0, 8)), (9, range(72, 80)), (12, range(96, 104))):  # past of ATR / after t+H
        out = perturbed(bar, slots)
        for k in base:
            np.testing.assert_array_equal(out[k][3], base[k][3], err_msg=f"{k} bar {bar}")
    out = perturbed(5, range(40, 44))  # inside the window: must change
    assert out["reach_up"][3, 0] != base["reach_up"][3, 0]


def test_same_centre_and_atr_as_input_map():
    main = flat_panel(14)
    cfg_m = mcfg(bins=10, span_atr=5.0, windows=["4h"])
    atr, comp = mm.atr_and_computable(main, ATR_P)
    np.testing.assert_array_equal(atr, compute_atr(main, ATR_P))
    # map: a single fine bar at ATR offset [1.6, 1.95] (price 103.2..103.9, ATR 2, close 100) in the last 4h of
    # bar 3 -> bin 6 ; target: the same price in the future window of bar 3 -> slot 7 (bin 6 + 1)
    t = 3
    ct = main.index[t] + main.bar_delta
    last = {ct - pd.Timedelta("30m"): (103.2, 103.9, 5.0)}
    fut = {ct + pd.Timedelta("30m"): (103.2, 103.9, 5.0)}
    base = {ts: (99.0, 101.0, 0.0) for ts in full_fine(main).index}
    fine_map = sparse_fine(main, {**{ts: v for ts, v in base.items() if ts != next(iter(last))}, **last})
    M, ok = mm.build_market_map(main, fine_map, cfg_m, ATR_P)
    assert ok[t, 0] and M.shape[2] == 10
    vp = M[t, 0, :, 0].astype(float)
    assert int(np.argmax(vp)) == 6
    fine_fut = sparse_fine(main, {**base, **fut})
    occ = fm.build_future_targets(main, fine_fut, cfg_m, ATR_P, H)["occ"][t, 0].astype(float)
    # all flat fine bars straddle bins 4/5; the displaced bar sits in bin 6 exactly like in the map
    assert occ[7] == pytest.approx(1 / 24, abs=1e-3)
    np.testing.assert_allclose(mm.bin_offsets_atr(cfg_m), (np.arange(10) + 0.5) - 5.0)


def test_fallback_without_fine_uses_main_bars():
    main = hand_panel()
    out = fm.build_future_targets(main, None, mcfg(), ATR_P, H)
    assert out["ok"][3, 0] and out["occ"][3, 0].astype(float).sum() == pytest.approx(1.0, abs=2e-3)


def test_cache_round_trip(tmp_path, monkeypatch):
    main = hand_panel()
    fine = full_fine(main)
    cfg = Config()
    cfg.data.data_dir = str(tmp_path)
    cfg.labels.atr_period, cfg.labels.horizon_bars = ATR_P, H
    cfg.market_map = mcfg(forecast=True)
    a = fm.build_future_targets_cached(cfg, main, fine)
    assert len(list((tmp_path / "cache").glob("future_*.npz"))) == 1
    monkeypatch.setattr(fm, "build_future_targets", lambda *x, **k: (_ for _ in ()).throw(AssertionError("rebuilt")))
    b = fm.build_future_targets_cached(cfg, main, fine)
    assert all(np.array_equal(a[k], b[k], equal_nan=True) for k in a)
    monkeypatch.undo()
    cfg.labels.horizon_bars = H + 1  # horizon is part of the key
    fm.build_future_targets_cached(cfg, main, fine)
    assert len(list((tmp_path / "cache").glob("future_*.npz"))) == 2
    # forecast flags do not change the INPUT map cache key
    k1 = mm._cache_key(cfg, main, fine)
    cfg.market_map = cfg.market_map.model_copy(update={"forecast": False, "forecast_weight": 0.9, "importance": True})
    assert mm._cache_key(cfg, main, fine) == k1


def test_auc_score():
    assert auc_score(np.array([0.1, 0.4, 0.35, 0.8]), np.array([0, 0, 1, 1])) == pytest.approx(0.75)
    assert auc_score(np.array([1.0, 1.0, 1.0, 1.0]), np.array([0, 1, 0, 1])) == pytest.approx(0.5)
    assert np.isnan(auc_score(np.array([0.1, 0.2]), np.array([1, 1])))


# ------------------------------------------------------------------------------------------ model / loss
C, MB = 5, 8


def fc_cfg(**train):
    cfg = small_cfg(**train)
    cfg.market_map.bins, cfg.market_map.forecast = MB, True
    return cfg


def fake_future(T, A, bins=MB, seed=0, span=6.0):
    rng = np.random.default_rng(seed)
    ru, rd = rng.uniform(0, 5, (T, A)).astype(np.float32), rng.uniform(0, 5, (T, A)).astype(np.float32)
    occ = rng.dirichlet(np.ones(bins + 2), size=(T, A)).astype(np.float16)
    ok = np.ones((T, A), bool)
    ok[:, 0] = np.arange(T) % 3 != 0
    return {"reach_up": ru, "reach_dn": rd, "occ": occ, "ok": ok}


@pytest.mark.parametrize("with_map", [True, False])
def test_forward_shapes_loss_and_backward(with_map):
    cfg = fc_cfg()
    cfg.market_map.enabled = with_map
    X, avail, lab = rand_data(T=120, A=4)
    maps = np.random.default_rng(0).normal(size=(120, 4, MB, C)).astype(np.float16) if with_map else None
    ds = WindowDataset(X, avail, lab, np.arange(30, 100), 24, maps=maps, future=fake_future(120, 4))
    b = ds.get_batch(np.arange(6))
    assert b["reach_up"].shape == (6, 4) and b["occ"].shape == (6, 4, MB + 2) and b["fut_mask"].dtype == torch.bool
    m = build_model(cfg.model, 5, 4, C if with_map else 0, MB if with_map else 0, True, MB)
    out = m(b["x"], b["asset_mask"], b.get("map"))
    assert out["touch_logits"].shape == (6, 4, MB) and out["occ_logits"].shape == (6, 4, MB + 2)
    loss = compute_loss(out, b, cfg)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in m.forecast_head.parameters() if p.grad is not None)
    assert m.forecast_head.pos.grad is not None
    # the forecast term is really added (and weighted)
    base = {k: v for k, v in b.items() if k != "fut_mask"}
    assert float(compute_loss(out, b, cfg)) > float(compute_loss(out, base, cfg))
    cfg.market_map.forecast_weight = 0.0
    assert float(compute_loss(out, b, cfg)) == pytest.approx(float(compute_loss(out, base, cfg)))
    if with_map:  # the bin tokens feed the head
        m.eval()
        o1 = m(b["x"], b["asset_mask"], b["map"])["touch_logits"]
        o2 = m(b["x"], b["asset_mask"], b["map"] * 0 + 1.0)["touch_logits"]
        assert (o1 - o2).abs().max() > 1e-6
        assert m.map_reader.last_tokens.shape == (6, 4, MB, cfg.model.d_model)


def test_forecast_off_model_has_no_head_and_linear_ignores():
    cfg = small_cfg()
    m = build_model(cfg.model, 5, 4)
    assert m.forecast_head is None
    x, mask = torch.randn(2, 4, 24, 5), torch.ones(2, 4, dtype=torch.bool)
    assert "touch_logits" not in m(x, mask)
    cfg.model.kind = "linear"
    assert "touch_logits" not in build_model(cfg.model, 5, 4, 0, 0, True, MB)(x, mask)


def test_train_one_records_climatology():
    cfg = fc_cfg(max_epochs=2, sample_stride=3)
    X, avail, lab = rand_data(T=300, A=3)
    fut = fake_future(300, 3)
    fold = Fold(np.arange(23, 200), np.arange(210, 260), np.arange(265, 290))
    tm = train_one(cfg, X, avail, lab, fold, seed=1, future=fut)
    assert tm.forecast and tm.forecast_bins == MB
    assert tm.clim_touch.shape == (MB,) and tm.clim_occ.shape == (MB + 2,)
    assert tm.clim_occ.sum() == pytest.approx(1.0, abs=1e-4) and (0 <= tm.clim_touch).all() and (tm.clim_touch <= 1).all()
    off = mm.bin_offsets_atr(cfg.market_map)
    # climatology is the touch frequency of the training split
    ok = fut["ok"][fold.train_idx[::3]]
    ru, rd = fut["reach_up"][fold.train_idx[::3]], fut["reach_dn"][fold.train_idx[::3]]
    assert tm.clim_touch.mean() == pytest.approx(
        np.mean(fm.touch_targets(ru[ok], rd[ok], off)), abs=0.08)
    # without targets: plain model
    assert not train_one(cfg, X, avail, lab, fold, seed=1).forecast


# ------------------------------------------------------------------------------------------ end to end
def synth_cfg(tmp_path, map_on, importance=False):
    ov = {"data.source": "synthetic", "data.symbols": ["BTCUSDT", "ETHUSDT"], "data.synthetic_bars": 1500,
          "data.synthetic_signal_strength": 0.3, "data.timeframe": "1h", "data.data_dir": str(tmp_path / "data"),
          "model.d_model": 16, "model.n_heads": 2, "model.temporal_layers": 1, "model.cross_layers": 1,
          "model.lookback": 48, "model.patch_len": 12, "model.patch_stride": 6, "labels.horizon_bars": 12,
          "features.regime_window": 240, "train.wf_folds": 2, "train.max_epochs": 2, "train.min_train_days": 25,
          "train.patience": 2, "train.device": "cpu", "train.sample_stride": 4,
          "train.artifacts_dir": str(tmp_path / "art"), "market_map.enabled": map_on, "market_map.forecast": True,
          "market_map.importance": importance, "market_map.bins": 16, "market_map.windows": ["4h", "1d"],
          "market_map.tpo_window": "1d", "market_map.structure_ks": [3], "market_map.fine_timeframe": "30m"}
    return Config.load(None, overrides=[f"{k}={json.dumps(v)}" for k, v in ov.items()])


FC_KEYS = ["touch_brier", "touch_brier_clim", "touch_bss", "touch_bss_near", "occ_ce", "occ_ce_clim", "occ_skill"] + [
    f"{n}{k}" for k in (1, 2, 3) for n in ("auc_up", "auc_dn", "dir_corr")]


@pytest.mark.parametrize("map_on", [True, False])
def test_walk_forward_final_predictor_explain(tmp_path, map_on):
    cfg = synth_cfg(tmp_path, map_on, importance=map_on)
    arrays = prepare_all(cfg)
    assert len(arrays) == 6 and (arrays[4] is not None) == map_on
    fut = arrays[5]
    assert fut["ok"].any() and fut["occ"].shape[2] == 18
    pset = run_walk_forward(cfg, arrays[0], arrays)
    rep = json.loads(cfg.artifacts_path("wf_report.json").read_text())
    assert len(rep["folds"]) == 2
    for f in rep["folds"]:
        assert f["forecast"]["n"] > 0
        for k in FC_KEYS:
            assert k in f["forecast"], k
        assert 0 < f["forecast"]["touch_brier"] < 1 and f["forecast"]["occ_ce"] > 0
        if map_on:
            from propformer.features.market_map import map_channel_names
            names = list(map_channel_names(cfg.market_map)) + ["ALL"]
            assert list(f["importance"]) == names
            for v in f["importance"].values():
                assert set(v) == {"d_trade_loss", "d_touch_brier", "d_occ_ce"}
            assert any(abs(v["d_trade_loss"]) > 0 for v in f["importance"].values())
        else:
            assert "importance" not in f
    assert rep["meta"]["forecast"]["touch_bss"] is not None and pset.meta["forecast"]["occ_skill"] is not None

    model_dir = train_final(cfg, arrays[0], arrays)
    meta = json.loads((model_dir / "meta.json").read_text())
    assert meta["forecast"] is True and len(meta["forecast_clim_touch"]) == 16 and len(meta["forecast_clim_occ"]) == 18
    pred = Predictor.load(model_dir)
    assert pred.uses_forecast and pred.uses_map == map_on
    panel = arrays[0]
    res = pred.predict_last(panel.tail(400))
    assert set(res) == {"BTCUSDT", "ETHUSDT"}
    for sp in res.values():
        assert sp.touch.shape == (16,) and sp.occ.shape == (18,)
        assert ((0 <= sp.touch) & (sp.touch <= 1)).all() and sp.occ.sum() == pytest.approx(1.0, abs=1e-4)
        assert sp.p_long.shape == (3,)

    lines: list[str] = []
    png = explain_map(cfg, pred, panel, None, "ETHUSDT", None, tmp_path / "out", echo=lines.append)
    assert png.exists() and png.stat().st_size > 1000
    assert any("+1 ATR" in ln and "clim" in ln for ln in lines)
    past = str(panel.index[-60])  # at least H bars before the end -> realized outcome is shown
    lines2: list[str] = []
    png2 = explain_map(cfg, pred, panel, None, "BTCUSDT", past, tmp_path / "out", echo=lines2.append)
    assert png2.exists() and any("realized" in ln for ln in lines2)


def test_defaults_off_leave_outputs_unchanged(tmp_path):
    cfg = Config()
    assert cfg.market_map.forecast is False and cfg.market_map.importance is False
    assert Config(**json.loads(cfg.model_dump_json())) == cfg
    cfg = synth_cfg(tmp_path, False)
    cfg.market_map.forecast = False
    arrays = prepare_all(cfg)
    assert len(arrays) == 4
    run_walk_forward(cfg, arrays[0], arrays)
    rep = json.loads(cfg.artifacts_path("wf_report.json").read_text())
    assert all("forecast" not in f and "importance" not in f for f in rep["folds"]) and "forecast" not in rep["meta"]
    meta = json.loads((train_final(cfg, arrays[0], arrays) / "meta.json").read_text())
    assert not any(k.startswith("forecast") for k in meta) and "market_map" not in meta
    pred = Predictor.load(tmp_path / "art" / "model")
    assert not pred.uses_forecast
    assert all(sp.touch is None for sp in pred.predict_last(arrays[0].tail(400)).values())
    # map on, forecast off: stored map config carries no forecast keys
    cfg2 = synth_cfg(tmp_path / "b", True)
    cfg2.market_map.forecast = False
    a2 = prepare_all(cfg2)
    meta2 = json.loads((train_final(cfg2, a2[0], a2) / "meta.json").read_text())
    assert not ({"forecast", "forecast_weight", "importance"} & set(meta2["market_map"]))


def test_top_zones_labels_empty_bins():
    import numpy as np
    from propformer.model.explain import top_zones
    M = np.zeros((4, 2)); M[1, 0] = 2.0; M[2, 1] = 1.0  # bins 0 and 3 are empty
    res = {"map": M, "attn": np.array([0.4, 0.3, 0.2, 0.1]), "offsets_atr": np.array([-1.5, -0.5, 0.5, 1.5]),
           "close": 100.0, "atr": 2.0, "channels": ["vp_4h", "vp_7d"]}
    z = top_zones(res, n=4)
    assert [q["channel"] for q in z] == ["(empty: no layer here)", "vp_4h", "vp_7d", "(empty: no layer here)"]
    assert z[0]["price"] == 97.0
