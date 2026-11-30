"""Forecast head: validation calibration toward climatology + parametric reach head."""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from propformer.model import build_model
from propformer.model.dataset import WindowDataset
from propformer.model.explain import explain_map
from propformer.model.forecast import (REACH_EPS, fit_lambda_occ, fit_lambda_touch, forecast_probs, reach_touch_prob,
                                       reach_touch_prob_np)
from propformer.model.predictor import Predictor
from propformer.model.train import compute_loss, prepare_all, run_walk_forward, save_members, train_final
from propformer.features.market_map import bin_offsets_atr

from test_future_map import C, MB, fake_future, fc_cfg, synth_cfg
from test_model import rand_data


# ------------------------------------------------------------------------------------------ lambda fit
def _synth_touch(n=4000, bins=12, seed=0):
    rng = np.random.default_rng(seed)
    clim = np.linspace(0.9, 0.1, bins)
    Y = (rng.random((n, bins)) < clim).astype(float)
    return clim, Y, rng


def brier(P, Y):
    return float(((P - Y) ** 2).mean())


def test_lambda_touch_noise_truth_and_never_worse():
    clim, Y, rng = _synth_touch()
    noise = np.clip(rng.random(Y.shape), 0.02, 0.98)
    lam0 = fit_lambda_touch(noise, Y, clim)
    assert lam0 <= 0.1
    assert lam0 in np.round(np.arange(21) / 20, 2)
    assert fit_lambda_touch(Y, Y, clim) == 1.0
    for P in (noise, Y, np.clip(Y * 0.5 + 0.25, 0, 1)):
        lam = fit_lambda_touch(P, Y, clim)
        cal = lam * P + (1 - lam) * clim
        assert brier(cal, Y) <= min(brier(P, Y), brier(np.broadcast_to(clim, Y.shape), Y)) + 1e-12


def test_lambda_occ_noise_and_truth():
    rng = np.random.default_rng(1)
    K, n = 10, 3000
    clim = rng.dirichlet(np.ones(K) * 3)
    T = np.stack([rng.dirichlet(clim * 40) for _ in range(n)])
    noise = rng.dirichlet(np.ones(K), size=n)
    assert fit_lambda_occ(noise, T, clim) <= 0.1
    assert fit_lambda_occ(T, T, clim) == 1.0

    def ce(Q):
        return float((-(T * np.log(np.clip(Q, 1e-9, None))).sum(-1)).mean())
    for Q in (noise, T):
        lam = fit_lambda_occ(Q, T, clim)
        assert ce(lam * Q + (1 - lam) * clim) <= min(ce(Q), ce(np.broadcast_to(clim, T.shape))) + 1e-9


def test_forecast_probs_shrinks_and_default_is_identity():
    out = {"touch_logits": torch.randn(2, 3, 5), "occ_logits": torch.randn(2, 3, 7)}
    off = np.linspace(-2, 2, 5)
    ct, co = np.full(5, 0.3), np.full(7, 1 / 7)
    t1, o1 = forecast_probs(out, off)
    assert torch.allclose(t1, out["touch_logits"].sigmoid()) and torch.allclose(o1, out["occ_logits"].softmax(-1))
    t0, o0 = forecast_probs(out, off, 0.0, 0.0, ct, co)
    assert torch.allclose(t0, torch.full_like(t0, 0.3)) and torch.allclose(o0, torch.full_like(o0, 1 / 7))
    th, oh = forecast_probs(out, off, 0.5, 0.5, ct, co)
    assert torch.allclose(th, 0.5 * t1 + 0.15) and torch.allclose(oh.sum(-1), torch.ones(2, 3))


# ------------------------------------------------------------------------------------------ reach head
def test_reach_head_shapes_loss_backward_and_monotone_touch():
    cfg = fc_cfg()
    cfg.market_map.forecast_kind = "reach"
    X, avail, lab = rand_data(T=120, A=4)
    ds = WindowDataset(X, avail, lab, np.arange(30, 100), 24, future=fake_future(120, 4))
    b = ds.get_batch(np.arange(6))
    m = build_model(cfg.model, 5, 4, 0, 0, True, MB, "reach")
    out = m(b["x"], b["asset_mask"])
    assert out["reach_mu"].shape == (6, 4, 2) and out["reach_logsig"].shape == (6, 4, 2)
    assert "touch_logits" not in out and "occ_logits" not in out
    assert float(out["reach_logsig"].min()) >= np.log(0.05) - 1e-6 and float(out["reach_logsig"].max()) <= np.log(3) + 1e-6
    loss = compute_loss(out, b, cfg)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in m.forecast_head.parameters() if p.grad is not None)
    base = {k: v for k, v in b.items() if k != "fut_mask"}
    assert float(compute_loss(out, b, cfg)) != pytest.approx(float(compute_loss(out, base, cfg)))
    assert REACH_EPS == 0.1

    off = bin_offsets_atr(cfg.market_map)
    p, occ = forecast_probs(out, off)
    assert occ is None and p.shape == (6, 4, MB)
    assert ((0 <= p) & (p <= 1)).all()
    up, dn = p[..., off > 0], p[..., off < 0]  # offsets ascending: up grows with k, dn with decreasing k
    assert (up[..., 1:] <= up[..., :-1] + 1e-7).all()
    assert (dn.flip(-1)[..., 1:] <= dn.flip(-1)[..., :-1] + 1e-7).all()
    # torch and numpy normal cdf agree
    pn = reach_touch_prob_np(out["reach_mu"].detach().numpy(), out["reach_logsig"].detach().numpy(), off)
    assert np.allclose(pn, p.detach().numpy(), atol=1e-5)
    assert torch.allclose(reach_touch_prob(torch.zeros(1, 2), torch.zeros(1, 2), torch.tensor([0.0, 1.0]))[0, 0],
                          torch.tensor(1.0))


# ------------------------------------------------------------------------------------------ old meta
def test_old_meta_loads_as_bins_uncalibrated(tmp_path):
    cfg = synth_cfg(tmp_path, False)
    arrays = prepare_all(cfg)
    model_dir = train_final(cfg, arrays[0], arrays)
    mp = model_dir / "meta.json"
    meta = json.loads(mp.read_text())
    assert meta["forecast_kind"] == "bins" and "forecast_lambda_touch" in meta
    for k in ("forecast_kind", "forecast_lambda_touch", "forecast_lambda_occ"):
        meta.pop(k)
    for m in meta["members"]:
        m.pop("lambda_touch", None), m.pop("lambda_occ", None)
    mp.write_text(json.dumps(meta))
    pred = Predictor.load(model_dir)
    assert all(m.forecast_kind == "bins" and m.lambda_touch == 1.0 and m.lambda_occ == 1.0 for m in pred.members)
    res = pred.predict_last(arrays[0].tail(400))
    assert all(sp.touch is not None and sp.occ is not None for sp in res.values())


# ------------------------------------------------------------------------------------------ end to end
FC_NEW = ["touch_bss", "touch_bss_near", "touch_bss_raw", "touch_bss_near_raw", "lambda_touch"]


@pytest.mark.parametrize("kind,map_on", [("bins", True), ("bins", False), ("reach", True), ("reach", False)])
def test_walk_forward_calibrated_metrics(tmp_path, kind, map_on):
    cfg = synth_cfg(tmp_path, map_on, importance=map_on)
    cfg.market_map.forecast_kind = kind
    arrays = prepare_all(cfg)
    run_walk_forward(cfg, arrays[0], arrays)
    rep = json.loads(cfg.artifacts_path("wf_report.json").read_text())
    for f in rep["folds"]:
        fc = f["forecast"]
        for k in FC_NEW:
            assert k in fc, k
        assert 0.0 <= fc["lambda_touch"] <= 1.0
        if kind == "bins":
            assert {"occ_skill", "occ_skill_raw", "lambda_occ"} <= set(fc)
            assert 0.0 <= fc["lambda_occ"] <= 1.0
        else:
            assert not any(k.startswith("occ") for k in fc) and "lambda_occ" not in fc
        if map_on:
            exp = {"d_trade_loss", "d_touch_brier"} | ({"d_occ_ce"} if kind == "bins" else set())
            assert all(set(v) == exp for v in f["importance"].values())
        # a calibrated forecast is never meaningfully worse than the climatology on the fit set; on the test set
        # it is bounded by the shrink: lambda = 0 gives exactly skill 0
        if fc["lambda_touch"] == 0.0:
            assert fc["touch_bss"] == pytest.approx(0.0, abs=1e-9)
    assert rep["meta"]["forecast"]["touch_bss_raw"] is not None


def test_calibration_off_gives_raw_equals_calibrated(tmp_path):
    cfg = synth_cfg(tmp_path, False)
    cfg.market_map.forecast_calibrate = False
    arrays = prepare_all(cfg)
    run_walk_forward(cfg, arrays[0], arrays)
    rep = json.loads(cfg.artifacts_path("wf_report.json").read_text())
    for f in rep["folds"]:
        fc = f["forecast"]
        assert fc["lambda_touch"] == 1.0 and fc["touch_bss"] == pytest.approx(fc["touch_bss_raw"])
        assert fc["occ_skill"] == pytest.approx(fc["occ_skill_raw"])


def test_reach_final_predictor_explain(tmp_path):
    cfg = synth_cfg(tmp_path, True)
    cfg.market_map.forecast_kind = "reach"
    arrays = prepare_all(cfg)
    model_dir = train_final(cfg, arrays[0], arrays)
    meta = json.loads((model_dir / "meta.json").read_text())
    assert meta["forecast_kind"] == "reach" and 0 <= meta["forecast_lambda_touch"] <= 1
    assert meta["market_map"]["forecast_kind"] == "reach"
    pred = Predictor.load(model_dir)
    assert pred.uses_forecast and pred.members[0].forecast_kind == "reach"
    panel = arrays[0]
    res = pred.predict_last(panel.tail(400))
    assert set(res) == {"BTCUSDT", "ETHUSDT"}
    for sp in res.values():
        assert sp.touch.shape == (16,) and ((0 <= sp.touch) & (sp.touch <= 1)).all() and sp.occ is None
    lines: list[str] = []
    png = explain_map(cfg, pred, panel, None, "ETHUSDT", None, tmp_path / "out", echo=lines.append)
    assert png.exists() and png.stat().st_size > 1000
    assert any("+1 ATR" in ln for ln in lines)
    past = str(panel.index[-60])
    png2 = explain_map(cfg, pred, panel, None, "BTCUSDT", past, tmp_path / "out", echo=lines.append)
    assert png2.exists() and any("realized" in ln for ln in lines)


def test_defaults_and_forecast_off_unchanged(tmp_path):
    from propformer.config import Config
    c = Config()
    assert c.market_map.forecast_calibrate is True and c.market_map.forecast_kind == "bins" and not c.market_map.forecast
    cfg = synth_cfg(tmp_path, True)
    cfg.market_map.forecast = False
    cfg.market_map.forecast_kind = "reach"  # ignored when the forecast is off
    a = prepare_all(cfg)
    meta = json.loads((train_final(cfg, a[0], a) / "meta.json").read_text())
    assert not any(k.startswith("forecast") for k in meta)
    assert not ({"forecast", "forecast_weight", "importance", "forecast_calibrate", "forecast_kind"}
                & set(meta["market_map"]))
