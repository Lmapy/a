import numpy as np

from propformer.config import TrainConfig
from propformer.model.dataset import WindowDataset, final_split, walk_forward_splits, window_asset_mask
from propformer.types import Labels


def make_labels(T, A, rng):
    valid = np.ones((T, A), bool)
    valid[-5:] = False
    cls = rng.integers(0, 3, (T, A)).astype(np.int64)
    r = rng.normal(size=(T, A)).astype(np.float32)
    cls[~valid], r[~valid] = -1, np.nan
    return Labels(cls, cls.copy(), r, r.copy(), np.ones((T, A)), valid)


def test_splits_purged_expanding():
    cfg = TrainConfig(wf_folds=4, min_train_days=20, embargo_bars=5, val_frac=0.2)
    H, L, bpd, n = 10, 24, 24, 2000
    folds = walk_forward_splits(n, bpd, cfg, H, L)
    assert len(folds) == 4
    gap = H + 5
    prev_end, prev_train = None, 0
    for f in folds:
        assert f.train_idx[0] == L
        assert f.train_idx[-1] + gap < f.val_idx[0] + 1 and f.val_idx[0] - f.train_idx[-1] > gap
        assert f.test_idx[0] - f.val_idx[-1] > gap
        assert np.intersect1d(f.train_idx, f.val_idx).size == 0
        assert np.intersect1d(f.val_idx, f.test_idx).size == 0
        if prev_end is not None:
            assert f.test_idx[0] == prev_end + 1
        prev_end = f.test_idx[-1]
        assert len(f.train_idx) > prev_train  # expanding
        prev_train = len(f.train_idx)
    assert prev_end == n - 1
    assert folds[0].test_idx[0] == L + 20 * 24


def test_final_split():
    cfg = TrainConfig(embargo_bars=5, val_frac=0.2)
    f = final_split(1000, 24, cfg, 10, 24)
    assert f.test_idx.size == 0
    assert f.val_idx[-1] == 1000 - 10 - 1
    assert f.val_idx[0] - f.train_idx[-1] > 15


def test_window_mask_and_batch():
    rng = np.random.default_rng(0)
    T, A, F, L = 100, 4, 3, 20
    X = rng.normal(size=(T, A, F)).astype(np.float32)
    avail = np.ones((T, A), bool)
    avail[:50, 3] = False
    avail[60, 1] = False
    m = window_asset_mask(avail, L)
    assert not m[: L - 1].any()
    assert not m[60, 1] and m[61, 1]
    assert not m[60, 3] and not m[65, 3]  # window mostly unavailable
    assert m[80, 3]
    labels = make_labels(T, A, rng)
    ds = WindowDataset(X, avail, labels, np.arange(0, T), L)
    assert ds.t.min() >= L - 1 and ds.t.max() <= T - 6
    b = ds.get_batch(np.arange(5))
    assert b["x"].shape == (5, A, L, F)
    t0 = int(b["t"][0])
    np.testing.assert_allclose(b["x"][0, 2].numpy(), X[t0 - L + 1: t0 + 1, 2])
    assert b["asset_mask"].dtype == b["label_mask"].dtype
    assert (b["label_mask"] <= b["asset_mask"]).all()
    assert (b["y_long"] >= 0).all() and not np.isnan(b["r_long"].numpy()).any()
    item = ds[0]
    assert item["x"].shape == (A, L, F)
    n = sum(len(bb["t"]) for bb in ds.iter_batches(16))
    assert n == len(ds)


def test_asset_dropout_keeps_one():
    rng = np.random.default_rng(1)
    T, A, F, L = 80, 5, 2, 10
    X = rng.normal(size=(T, A, F)).astype(np.float32)
    avail = np.ones((T, A), bool)
    labels = make_labels(T, A, rng)
    ds = WindowDataset(X, avail, labels, np.arange(T), L, asset_dropout=0.9, train=True)
    b = ds.get_batch(np.arange(len(ds)))
    assert (b["asset_mask"].sum(1) >= 1).all()
    assert b["asset_mask"].float().mean() < 0.6
    assert (b["label_mask"] <= b["asset_mask"]).all()
