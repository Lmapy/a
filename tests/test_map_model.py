"""Market-map reader: model, dataset, training, predictor, explain and live wiring (no real map builder)."""
from __future__ import annotations

import json
import sys
import types as pytypes

import numpy as np
import pandas as pd
import pytest
import torch

from propformer.execution.live import LiveTrader
from propformer.model import PropFormer, build_model
from propformer.model.dataset import Fold, WindowDataset
from propformer.model.explain import explain_map
from propformer.model.predictor import Predictor
from propformer.model.train import compute_loss, predict_arrays, save_members, train_one
from propformer.types import MarketPanel

from test_execution import Clock, FakePredictor, Rig, T0, fake_panel
from test_model import rand_data, small_cfg

BINS, C = 8, 5
NAMES = [f"layer{i}" for i in range(C)]


def map_cfg(**train):
    cfg = small_cfg(**train)
    cfg.market_map.enabled, cfg.market_map.bins = True, BINS
    return cfg


def rand_maps(T, A, seed=0):
    return np.random.default_rng(seed).normal(size=(T, A, BINS, C)).astype(np.float16)


def test_forward_with_map_shapes_masked_no_nan():
    m = PropFormer(5, 4, small_cfg().model, map_channels=C, map_bins=BINS)
    x, mp = torch.randn(3, 4, 24, 5), torch.randn(3, 4, BINS, C)
    mask = torch.tensor([[1, 1, 0, 1], [0, 0, 0, 0], [1, 0, 0, 0]], dtype=torch.bool)
    for mode in (m.eval, m.train):
        mode()
        o = m(x, mask, mp)
        assert o["long_logits"].shape == (3, 4, 3) and o["short_r"].shape == (3, 4)
        assert all(torch.isfinite(v).all() for v in o.values())
    m.eval()
    m.keep_attn = True
    m(x, mask, mp)
    assert m.last_map_attn.shape == (3, 4, BINS) and not m.last_map_attn.requires_grad
    np.testing.assert_allclose(m.last_map_attn.sum(-1).numpy(), 1.0, atol=1e-5)


def test_no_map_is_unchanged_and_linear_ignores_map():
    cfg = small_cfg()
    m = build_model(cfg.model, 5, 4).eval()
    assert m.map_reader is None
    x, mask = torch.randn(2, 4, 24, 5), torch.ones(2, 4, dtype=torch.bool)
    a, b = m(x, mask), m(x, mask, None)
    assert torch.equal(a["long_logits"], b["long_logits"])
    cfg.model.kind = "linear"
    lin = build_model(cfg.model, 5, 4, C, BINS)
    assert torch.equal(lin(x, mask)["long_r"], lin(x, mask, torch.randn(2, 4, BINS, C))["long_r"])


def test_output_changes_with_map():
    torch.manual_seed(0)
    m = PropFormer(5, 4, small_cfg().model, C, BINS).eval()
    x, mask = torch.randn(2, 4, 24, 5), torch.ones(2, 4, dtype=torch.bool)
    o1 = m(x, mask, torch.randn(2, 4, BINS, C))
    o2 = m(x, mask, torch.randn(2, 4, BINS, C))
    assert (o1["long_logits"] - o2["long_logits"]).abs().max() > 1e-6


def test_dataset_batches_carry_map():
    X, avail, lab = rand_data(T=120, A=3)
    maps = rand_maps(120, 3)
    ds = WindowDataset(X, avail, lab, np.arange(30, 100), 24, maps=maps)
    b = ds.get_batch(np.array([0, 5]))
    assert b["map"].shape == (2, 3, BINS, C) and b["map"].dtype == torch.float32
    np.testing.assert_allclose(b["map"][1].numpy(), maps[ds.t[5]].astype(np.float32))
    assert ds[0]["map"].shape == (3, BINS, C)
    assert "map" not in WindowDataset(X, avail, lab, np.arange(30, 100), 24).get_batch(np.array([0]))


def test_training_step_with_maps_reduces_loss():
    torch.manual_seed(0)
    cfg = map_cfg()
    cfg.model.dropout = 0.0
    X, avail, lab = rand_data(T=120, A=4)
    ds = WindowDataset(X, avail, lab, np.arange(30, 100), 24, maps=rand_maps(120, 4))
    b = ds.get_batch(np.arange(16))
    m = build_model(cfg.model, 5, 4, C, BINS)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    losses = []
    for _ in range(25):
        loss = compute_loss(m(b["x"], b["asset_mask"], b["map"]), b, cfg)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss))
    assert losses[-1] < losses[0] - 0.05


def test_train_one_with_maps_end_to_end():
    cfg = map_cfg(max_epochs=2, sample_stride=3)
    X, avail, lab = rand_data(T=300, A=3)
    maps = rand_maps(300, 3)
    fold = Fold(np.arange(23, 200), np.arange(210, 260), np.arange(265, 290))
    tm = train_one(cfg, X, avail, lab, fold, seed=1, maps=maps)
    assert tm.map_channels == C and tm.map_bins == BINS
    pl, ps, rl, rs = predict_arrays([tm], X, avail, fold.test_idx, 24, torch.device("cpu"), 16, maps)
    assert pl.shape == (25, 3, 3) and np.isfinite(pl).all()
    pl2, *_ = predict_arrays([tm], X, avail, fold.test_idx, 24, torch.device("cpu"), 16, maps * np.float16(0))
    assert np.abs(pl - pl2).max() > 1e-6  # the trained model really uses the map


# ----------------------------------------------------------------------------- predictor / explain / live
def fake_map_module(monkeypatch, calls=None):
    def names(mcfg):
        return list(NAMES)

    def build(panel, fine, mcfg, atr_period, t_indices=None):
        if calls is not None:
            calls.append(fine)
        t = np.arange(panel.T) if t_indices is None else np.asarray(t_indices)
        M = np.stack([np.random.default_rng(int(i)).normal(size=(panel.A, mcfg.bins, C)) for i in t]).astype(np.float16)
        return M, np.ones((len(t), panel.A), bool)

    mod = pytypes.ModuleType("propformer.features.market_map")
    mod.map_channel_names, mod.build_market_map = names, build
    mod.build_market_map_cached = lambda cfg, panel, fine: build(panel, fine, cfg.market_map, cfg.labels.atr_period)
    monkeypatch.setitem(sys.modules, "propformer.features.market_map", mod)


@pytest.fixture
def saved_model(tmp_path, monkeypatch):
    fake_map_module(monkeypatch)
    cfg = map_cfg(max_epochs=2)
    T, syms = 300, ["AAAUSDT", "BBBUSDT", "CCCUSDT"]
    X, avail, lab = rand_data(T=T, A=3, F=5)
    maps = np.stack([np.random.default_rng(i).normal(size=(3, BINS, C)) for i in range(T)]).astype(np.float16)
    fold = Fold(np.arange(23, 200), np.arange(210, 270), np.zeros(0, np.int64))
    tm = train_one(cfg, X, avail, lab, fold, 3, maps=maps)
    save_members(cfg, [tm], tmp_path / "model", syms, "1h", None, "2024-01-01")

    def fake_build_features(p, fcfg):
        Xf = np.zeros((p.T, p.A, 5), np.float32)
        for j in range(p.A):
            Xf[:, j, 0] = np.nan_to_num(p.close[:, j]) % 2 - 1
        return Xf, p.valid()

    monkeypatch.setattr("propformer.features.engineering.build_features", fake_build_features)
    idx = pd.date_range("2024-01-01", periods=T, freq="1h", tz="UTC")
    c = 100 + np.cumsum(np.random.default_rng(0).normal(size=(T, 3)), 0)
    panel = MarketPanel(idx, syms, "1h", c, c * 1.003, c * 0.997, c, np.full((T, 3), 1000.0), np.zeros((T, 3)))
    return cfg, Predictor.load(tmp_path / "model"), panel


def test_predictor_roundtrip_with_map(saved_model, tmp_path, monkeypatch):
    cfg, pred, panel = saved_model
    meta = json.loads((tmp_path / "model" / "meta.json").read_text())
    assert meta["map_channels"] == C and meta["map_bins"] == BINS and meta["map_channel_names"] == NAMES
    assert meta["market_map"]["bins"] == BINS
    assert pred.uses_map and pred.map_cfg.bins == BINS
    calls: list = []
    fake_map_module(monkeypatch, calls)
    res = pred.predict_last(panel, panel)  # any MarketPanel stands in for fine bars
    assert set(res) == {"AAAUSDT", "BBBUSDT", "CCCUSDT"} and calls and calls[-1] is not None
    ps = pred.predict_panel(panel, panel)
    np.testing.assert_allclose(ps.p_long[-1, 0], res["AAAUSDT"].p_long, atol=1e-4)
    pred.predict_last(panel)  # no fine data: warns and falls back, still predicts
    assert calls[-1] is None


def test_old_model_without_map_meta_loads(tmp_path):
    cfg = small_cfg(max_epochs=1)
    X, avail, lab = rand_data(T=200, A=3, F=5)
    tm = train_one(cfg, X, avail, lab, Fold(np.arange(23, 120), np.arange(125, 160), np.zeros(0, np.int64)), 1)
    save_members(cfg, [tm], tmp_path / "m", ["A", "B", "C"], "1h", None, "x")
    meta = json.loads((tmp_path / "m" / "meta.json").read_text())
    for k in ("map_channels", "map_bins", "market_map", "map_channel_names"):
        meta.pop(k, None)
    (tmp_path / "m" / "meta.json").write_text(json.dumps(meta))
    assert not Predictor.load(tmp_path / "m").uses_map


def test_explain_writes_png(saved_model, tmp_path):
    cfg, pred, panel = saved_model
    lines: list[str] = []
    png = explain_map(cfg, pred, panel, None, "BBBUSDT", None, tmp_path / "out", echo=lines.append)
    assert png.exists() and png.stat().st_size > 1000 and png.suffix == ".png"
    text = "\n".join(lines)
    assert "top attended zones" in text and "channel saliency" in text and NAMES[0] in text
    assert sum(ln.strip().startswith("price ") for ln in lines) == 5
    png2 = explain_map(cfg, pred, panel, None, "AAAUSDT", str(panel.index[-30]), tmp_path / "out",
                       echo=lambda s: None)
    assert png2.exists() and png2 != png
    with pytest.raises(ValueError):
        explain_map(cfg, pred, panel, None, "NOPE", None, tmp_path / "out", echo=lambda s: None)


class MapPredictor(FakePredictor):
    uses_map = True

    def __init__(self, cfg, symbols):
        super().__init__(cfg, symbols)
        self.fines = []

    def predict_last(self, panel, fine=None):
        self.fines.append(fine)
        return super().predict_last(panel)


def test_live_trader_passes_fine_feed(tmp_path):
    rig = Rig(tmp_path)
    pred = MapPredictor(rig.cfg, rig.symbols)
    fine_calls = []

    def fine_feed():
        fine_calls.append(1)
        return fake_panel(Clock.now, rig.symbols, rig.prices)

    tr = LiveTrader(rig.cfg, rig.broker, pred, lambda: fake_panel(Clock.now, rig.symbols, rig.prices), rig.notifier,
                    rig.store, rig.trades, clock=lambda: Clock.now, initial_balance=100_000.0, fine_feed=fine_feed)
    Clock.now = T0
    tr.step(T0)
    assert fine_calls == [1] and isinstance(pred.fines[0], MarketPanel)
    assert list(tr.book) == ["BTCUSDT"]
