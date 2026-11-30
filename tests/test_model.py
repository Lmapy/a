import json
import math
import time

import numpy as np
import pandas as pd
import pytest
import torch

from propformer.config import Config
from propformer.model import PropFormer, build_model
from propformer.model.dataset import Fold, WindowDataset
from propformer.model.predictor import Predictor
from propformer.model.train import (compute_loss, fit_temperature, predict_arrays, run_walk_forward,
                                    save_members, train_one)
from propformer.types import Labels, MarketPanel


def small_cfg(**train):
    cfg = Config()
    cfg.model.lookback, cfg.model.patch_len, cfg.model.patch_stride = 24, 6, 3
    cfg.model.d_model, cfg.model.n_heads, cfg.model.temporal_layers, cfg.model.cross_layers = 16, 2, 1, 1
    cfg.train.max_epochs, cfg.train.patience, cfg.train.warmup_steps, cfg.train.batch_size = 3, 3, 5, 32
    cfg.train.device, cfg.train.val_frac = "cpu", 0.2
    for k, v in train.items():
        setattr(cfg.train, k, v)
    return cfg


def rand_data(T=400, A=4, F=5, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(T, A, F)).astype(np.float32)
    avail = np.ones((T, A), bool)
    avail[:30, A - 1] = False
    sig = X[:, :, 0]  # learnable: class depends on feature 0
    cls = np.where(sig > 0.5, 0, np.where(sig < -0.5, 1, 2)).astype(np.int64)
    r = (np.where(cls == 0, 2.0, np.where(cls == 1, -1.0, 0.0)) + 0.1 * rng.normal(size=(T, A))).astype(np.float32)
    valid = avail.copy()
    valid[-10:] = False
    cls2 = np.where(valid, cls, -1)
    r2 = np.where(valid, r, np.nan).astype(np.float32)
    lab = Labels(cls2, cls2.copy(), r2, r2.copy(), np.ones((T, A)), valid)
    return X, avail, lab


def test_forward_shapes_masked_no_nan():
    cfg = small_cfg()
    m = PropFormer(5, 4, cfg.model).eval()
    x = torch.randn(3, 4, 24, 5)
    mask = torch.tensor([[1, 1, 0, 1], [0, 0, 0, 0], [1, 0, 0, 0]], dtype=torch.bool)
    o = m(x, mask)
    assert o["long_logits"].shape == (3, 4, 3) and o["short_r"].shape == (3, 4)
    for v in o.values():
        assert torch.isfinite(v).all()
    m.train()
    o = m(x, mask)
    assert all(torch.isfinite(v).all() for v in o.values())
    # masked asset must not influence others
    x2 = x.clone()
    x2[0, 2] = 100.0
    m.eval()
    a, b = m(x, mask), m(x2, mask)
    torch.testing.assert_close(a["long_logits"][0, 0], b["long_logits"][0, 0], atol=1e-4, rtol=1e-4)
    assert build_model(Config().model.model_copy(update={"kind": "linear"}), 5, 4)(x, mask)["long_r"].shape == (3, 4)


def test_default_param_count():
    n = sum(p.numel() for p in build_model(Config().model, 20, 10).parameters())
    assert 300_000 < n < 700_000


@pytest.mark.slow
def test_overfit_tiny_batch():
    torch.manual_seed(0)
    cfg = small_cfg()
    cfg.train.label_smoothing = 0.0
    X, avail, lab = rand_data(T=120)
    ds = WindowDataset(X, avail, lab, np.arange(120), 24)
    b = ds.get_batch(np.arange(16))
    model = PropFormer(5, 4, cfg.model)
    model.eval()  # no dropout noise
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    first = None
    for i in range(100):
        loss = compute_loss(model(b["x"], b["asset_mask"]), b, cfg)
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = first or float(loss.detach())
    assert float(loss) < 0.4 * first


def test_temperature_bounds():
    torch.manual_seed(0)
    y = torch.randint(0, 3, (500,))
    lg = torch.randn(500, 3) * 10  # grossly overconfident
    mask = torch.ones(500, dtype=torch.bool)
    t = fit_temperature(lg, y, mask)
    assert math.isfinite(t) and 0.5 <= t <= 5.0 and t > 1.5
    assert fit_temperature(lg[:3], y[:3], mask[:3]) == 1.0


@pytest.mark.slow
def test_train_one_end_to_end_and_predict():
    cfg = small_cfg(max_epochs=4, sample_stride=2)
    X, avail, lab = rand_data()
    fold = Fold(np.arange(23, 280), np.arange(290, 340), np.arange(345, 390))
    tm = train_one(cfg, X, avail, lab, fold, seed=1)
    assert 1 <= tm.best_epoch <= 4 and len(tm.history) >= 1
    assert 0.5 <= tm.temp_long <= 5 and 0.5 <= tm.temp_short <= 5
    pl, ps, rl, rs = predict_arrays([tm], X, avail, fold.test_idx, 24, torch.device("cpu"), 16)
    assert pl.shape == (45, 4, 3) and rl.shape == (45, 4)
    ok = np.isfinite(pl).all(-1)
    np.testing.assert_allclose(pl[ok].sum(-1), 1.0, atol=1e-4)
    assert ok[:, :3].all()  # last asset available too at t>=345
    # masked asset -> NaN
    av2 = avail.copy()
    av2[:, 1] = False
    pl2, *_ = predict_arrays([tm], X, av2, fold.test_idx, 24)
    assert np.isnan(pl2[:, 1]).all() and np.isfinite(pl2[:, 0]).all()


@pytest.mark.slow
def test_walk_forward_report(tmp_path):
    cfg = small_cfg(max_epochs=2, wf_folds=2, min_train_days=5, embargo_bars=2, artifacts_dir=str(tmp_path))
    cfg.labels.horizon_bars = 4
    X, avail, lab = rand_data(T=300)
    lab.atr[:] = 0.01
    idx = pd.date_range("2024-01-01", periods=300, freq="1h", tz="UTC")
    c = np.full((300, 4), 100.0)
    panel = MarketPanel(idx, list("ABCD"), "1h", c, c, c, c, c, np.zeros((300, 4)))
    ps = run_walk_forward(cfg, arrays=(panel, X, avail, lab))
    assert np.isfinite(ps.p_long).any()
    rep = json.loads((tmp_path / "wf_report.json").read_text())
    assert len(rep["folds"]) == 2 and "trades" in rep["folds"][0]
    assert (tmp_path / "oos_predictions.npz").exists()


@pytest.mark.slow
def test_save_load_predictor(tmp_path, monkeypatch):
    import sys
    import types as pytypes

    cfg = small_cfg(max_epochs=2)
    X, avail, lab = rand_data(T=300, A=3, F=5)
    fold = Fold(np.arange(23, 200), np.arange(210, 270), np.zeros(0, np.int64))
    tm = train_one(cfg, X, avail, lab, fold, 3)
    save_members(cfg, [tm], tmp_path / "model", ["AAAUSDT", "BBBUSDT", "CCCUSDT"], "1h", None, "2024-01-01")
    pred = Predictor.load(tmp_path / "model")
    assert pred.symbols == ["AAAUSDT", "BBBUSDT", "CCCUSDT"] and pred.lookback == 24

    T = 300
    idx = pd.date_range("2024-01-01", periods=T, freq="1h", tz="UTC")
    closes = 100 + np.cumsum(np.random.default_rng(0).normal(size=(T, 3)), 0)
    # panel: different order, one symbol missing, one extra
    syms = ["CCCUSDT", "ZZZUSDT", "AAAUSDT"]
    cc = closes[:, [2, 0, 0]]
    panel = MarketPanel(idx, syms, "1h", cc, cc, cc, cc, cc, np.zeros((T, 3)))

    def fake_build_features(p, fcfg):
        Xf = np.zeros((p.T, p.A, 5), np.float32)
        for j in range(p.A):
            Xf[:, j, 0] = np.nan_to_num(p.close[:, j]) % 2 - 1
        return Xf, p.valid()

    mod = pytypes.ModuleType("propformer.features.engineering")
    mod.build_features = fake_build_features
    monkeypatch.setitem(sys.modules, "propformer.features.engineering", mod)
    res = pred.predict_last(panel)
    assert set(res) == {"CCCUSDT", "AAAUSDT"}  # BBB missing -> masked, ZZZ ignored
    for sp in res.values():
        assert sp.p_long.shape == (3,) and abs(sp.p_long.sum() - 1) < 1e-4
    ps = pred.predict_panel(panel)
    assert ps.symbols == pred.symbols and np.isnan(ps.p_long[-1, 1]).all() and ps.has(T - 1, 0)
    # consistent with predict_last
    np.testing.assert_allclose(ps.p_long[-1, 0], res["AAAUSDT"].p_long, atol=1e-4)


def test_final_epochs_resolution(tmp_path):
    from propformer.model.train import final_epochs
    cfg = small_cfg(artifacts_dir=str(tmp_path))
    assert final_epochs(cfg) is None  # no walk-forward report yet -> early stopping
    (tmp_path / "wf_report.json").write_text(json.dumps({"folds": [
        {"best_epochs": [11]}, {"best_epochs": [10]}, {"best_epochs": [4]}, {"best_epochs": [6]}]}))
    assert final_epochs(cfg) == 8  # median of the folds' best epochs
    cfg.train.final_epochs = 3
    assert final_epochs(cfg) == 3
    cfg.train.final_epochs = 0
    assert final_epochs(cfg) is None


def test_train_one_fixed_epochs_runs_exactly_n_and_keeps_last():
    cfg = small_cfg(max_epochs=10, patience=1, sample_stride=4)
    X, avail, lab = rand_data(T=200)
    fold = Fold(np.arange(23, 140), np.arange(150, 170), np.arange(175, 190))
    tm = train_one(cfg, X, avail, lab, fold, seed=2, fixed_epochs=2)
    assert len(tm.history) == 2 and tm.best_epoch == 2  # no early stop, last weights kept
