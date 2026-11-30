from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import pytest

from propformer.config import FeatureConfig, LabelConfig, ModelConfig
from propformer.data import generate_synthetic_panel
from propformer.features import FEATURE_NAMES, build_features, compute_atr, feature_names
from propformer.features.structure import structure_features
from propformer.model.predictor import Predictor
from propformer.types import MarketPanel

BASE = dict(vol_window=48, long_window=96, regime_window=200, ema_span=24, clip=5.0)
CFG = FeatureConfig(**BASE, structure=True, structure_ks=[3, 6], trend_ema_fast=10, trend_ema_slow=40)


@pytest.fixture(scope="module")
def panel():
    return generate_synthetic_panel(["AAA", "BBB", "CCC"], "1h", n_bars=1500, seed=3)


@pytest.fixture(scope="module")
def feats(panel):
    return build_features(panel, CFG)


@pytest.mark.parametrize("k", [300, 777, 1200])
def test_causality_prefix(panel, feats, k):
    X, avail = feats
    Xk, ak = build_features(panel.iloc(slice(0, k)), CFG)
    np.testing.assert_array_equal(ak, avail[:k])
    np.testing.assert_allclose(Xk, X[:k], rtol=1e-5, atol=1e-6)


def test_future_perturbation(panel):
    s0 = structure_features(panel, CFG)
    p2 = panel.iloc(slice(0, panel.T))
    for n in ("close", "high", "low", "open"):
        a = getattr(p2, n).copy()
        a[1000:] *= 1.5
        setattr(p2, n, a)
    s1 = structure_features(p2, CFG)
    for n in s0:
        np.testing.assert_allclose(s1[n][:1000], s0[n][:1000], rtol=1e-9, atol=1e-12, equal_nan=True, err_msg=n)


def test_names_and_default_unchanged(panel, feats):
    X, avail_s = feats
    assert X.shape[-1] == len(feature_names(CFG)) == len(FEATURE_NAMES) + 2 * 6 + 1
    off = FeatureConfig(**BASE)
    Xo, ao = build_features(panel, off)
    assert Xo.shape[-1] == len(feature_names(off)) == len(FEATURE_NAMES)
    assert feature_names(off) == FEATURE_NAMES
    both = ao & avail_s
    np.testing.assert_array_equal(X[..., : len(FEATURE_NAMES)][both], Xo[both])
    assert not (avail_s & ~ao).any()  # structure only removes availability


def _hand_panel():
    n = 60
    close = np.full(n, 100.0)
    high = np.full(n, 100.5)
    low = np.full(n, 99.5)
    high[10] = 110.0  # swing high (confirmed at 12)
    low[6] = 95.0  # swing low
    low[20] = 97.0  # HL
    close[30], high[30] = 112.0, 112.5  # BOS above 110; itself a pivot high (HH), confirmed at 32
    high[40] = 108.0  # LH (confirmed at 42)
    low[50] = 90.0  # LL (confirmed at 52)
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    z = np.zeros((n, 1))
    return MarketPanel(index=idx, symbols=["X"], timeframe="1h", open=close[:, None].copy(),
                       high=high[:, None], low=low[:, None], close=close[:, None], volume=z + 1, funding=z)


def test_hand_built_bos():
    p = _hand_panel()
    k = 2
    cfg = FeatureConfig(structure=True, structure_ks=[k], trend_ema_fast=5, trend_ema_slow=10)
    f = structure_features(p, cfg)
    atr = compute_atr(p, 14)[:, 0]
    bos, fl, tr = f[f"st{k}_bos"][:, 0], f[f"st{k}_from_level"][:, 0], f[f"st{k}_trend"][:, 0]
    assert bos[30] == pytest.approx(1.0)
    assert bos[33] == pytest.approx(np.exp(-3 / (2 * k)))
    assert bos[31] < bos[30]
    assert fl[30] == pytest.approx((112.0 - 110.0) / atr[30])
    assert fl[35] == pytest.approx((100.0 - 110.0) / atr[35])
    assert f[f"st{k}_break_dist"][30, 0] == pytest.approx(min(2.0 / atr[30], 5.0))
    assert f[f"st{k}_dist_high"][20, 0] == pytest.approx((100.0 - 110.0) / atr[20])
    assert f[f"st{k}_dist_low"][20, 0] == pytest.approx((100.0 - 95.0) / atr[20])
    assert bos[25] == 0 and fl[25] == 0
    assert np.isnan(bos[:12]).all()
    assert tr[32] == 1.0  # HH + HL
    assert tr[42] == 0.0  # LH + HL
    assert tr[52] == -1.0  # LH + LL


def test_speed():
    p = generate_synthetic_panel([f"S{i}" for i in range(10)], "1h", n_bars=20000, seed=1)
    t0 = time.time()
    structure_features(p, FeatureConfig(structure=True, structure_ks=[10, 20]))
    assert time.time() - t0 < 10


def test_predictor_old_meta_without_structure(tmp_path):
    fc = FeatureConfig().model_dump()
    for key in ("structure", "structure_ks", "trend_ema_fast", "trend_ema_slow"):
        fc.pop(key)
    meta = {"model_cfg": ModelConfig().model_dump(), "members": [], "symbols": ["A"], "timeframe": "1h",
            "feature_cfg": fc, "label_cfg": LabelConfig().model_dump(), "n_features": len(FEATURE_NAMES)}
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    pr = Predictor.load(tmp_path)
    assert pr.feature_cfg.structure is False
    panel = generate_synthetic_panel(["A"], "1h", n_bars=300, seed=2)
    pr._arrays(panel)  # matches
    pr.meta["n_features"] = len(FEATURE_NAMES) + 1
    with pytest.raises(ValueError, match="feature mismatch"):
        pr._arrays(panel)
