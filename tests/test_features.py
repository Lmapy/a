from __future__ import annotations

import numpy as np
import pytest

from propformer.config import FeatureConfig
from propformer.data import generate_synthetic_panel
from propformer.features import FEATURE_NAMES, build_features, compute_atr

CFG = FeatureConfig(vol_window=48, long_window=96, regime_window=200, ema_span=24, clip=5.0)


@pytest.fixture(scope="module")
def panel():
    return generate_synthetic_panel(["AAA", "BBB", "CCC"], "1h", n_bars=1500, seed=3)


@pytest.fixture(scope="module")
def feats(panel):
    return build_features(panel, CFG)


def test_shapes_and_finite(panel, feats):
    X, avail = feats
    assert X.shape == (panel.T, panel.A, len(FEATURE_NAMES)) and X.dtype == np.float32
    assert avail.shape == (panel.T, panel.A) and avail.dtype == bool
    assert np.isfinite(X).all() and np.abs(X).max() <= CFG.clip + 1e-6
    assert avail[-1].all()


def test_warmup_unavailable(panel, feats):
    _, avail = feats
    assert not avail[:150].any()  # r168 needs 168 bars
    assert avail[400:, :2].all()
    # last symbol is NaN for the first 10 % of bars
    assert not avail[: int(0.1 * panel.T), -1].any()


@pytest.mark.parametrize("k", [300, 777, 1200])
def test_causality(panel, feats, k):
    X, avail = feats
    Xk, ak = build_features(panel.iloc(slice(0, k)), CFG)
    np.testing.assert_array_equal(ak, avail[:k])
    np.testing.assert_allclose(Xk, X[:k], rtol=1e-5, atol=1e-6)


def test_future_change_does_not_affect_past(panel, feats):
    X, _ = feats
    p2 = panel.iloc(slice(0, panel.T))
    p2.close = p2.close.copy()
    p2.close[1000:] *= 1.5
    X2, _ = build_features(p2, CFG)
    np.testing.assert_allclose(X2[:1000], X[:1000], rtol=1e-5, atol=1e-6)


def test_atr(panel):
    atr = compute_atr(panel, 14)
    assert atr.shape == (panel.T, panel.A)
    assert np.isnan(atr[:13, 0]).all() and np.isfinite(atr[14:, 0]).all()
    assert (atr[14:, 0] > 0).all()
    # equals manual rolling mean of true range at one point
    t = 100
    j = 0
    tr = [max(panel.high[i, j] - panel.low[i, j], abs(panel.high[i, j] - panel.close[i - 1, j]),
              abs(panel.low[i, j] - panel.close[i - 1, j])) for i in range(t - 13, t + 1)]
    assert np.isclose(atr[t, j], np.mean(tr))
