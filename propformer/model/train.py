"""Training, walk-forward evaluation and final fit (DESIGN 5.5)."""
from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from ..config import Config
from ..features.future_map import touch_targets
from ..features.market_map import bin_offsets_atr
from ..types import CLASS_SL, CLASS_TP, Labels, MarketPanel, PredictionSet
from ..utils import read_json, atomic_write_json, get_logger, resolve_device, set_seed, timeframe_to_seconds
from .dataset import Fold, WindowDataset, final_split, walk_forward_splits
from .forecast import (MIN_CALIB_ROWS, fit_lambda_occ, fit_lambda_touch, forecast_probs, has_forecast, is_reach,
                       reach_target)
from .transformer import build_model

log = get_logger(__name__)

MODEL_VERSION = 1
TEMP_MIN, TEMP_MAX = 0.5, 5.0
REG_CLIP_LO, REG_CLIP_HI_PAD = -1.5, 0.5  # reg target clipped to [-1.5, tp_R + 0.5]
LR_FLOOR_FRAC = 0.01  # cosine decays to this fraction of lr
NORM_MAX_SAMPLES = 2_000_000  # rows used to fit normaliser stats


@dataclass
class TrainedModel:
    state_dict: dict
    norm_mean: np.ndarray
    norm_std: np.ndarray
    temp_long: float = 1.0
    temp_short: float = 1.0
    history: list = field(default_factory=list)
    best_epoch: int = 0
    val_metrics: dict = field(default_factory=dict)
    n_features: int = 0
    n_assets: int = 0
    clip: float = 5.0
    model_cfg: Optional[dict] = None  # ModelConfig dump (needed to rebuild the module)
    map_channels: int = 0  # market-map layers the module reads (0 = no map)
    map_bins: int = 0
    forecast: bool = False  # module has the where-will-price-go head
    forecast_bins: int = 0
    clim_touch: Optional[np.ndarray] = None  # (bins,) train-split touch base rate
    clim_occ: Optional[np.ndarray] = None  # (bins + 2,) train-split mean occupancy
    forecast_kind: str = "bins"  # "bins" | "reach"
    lambda_touch: float = 1.0  # validation shrink of P(touch) toward clim_touch (1 = uncalibrated)
    lambda_occ: float = 1.0  # same for the occupancy (bins kind only)


# --------------------------------------------------------------------------- setup helpers
def setup_torch(cfg: Config):
    if cfg.train.threads > 0:
        torch.set_num_threads(cfg.train.threads)
    return resolve_device(cfg.train.device)


def bars_per_day(timeframe: str) -> float:
    return 86400.0 / timeframe_to_seconds(timeframe)


def prepare_arrays(cfg: Config, panel: Optional[MarketPanel] = None):
    """Load/accept a panel and build (panel, X, avail, labels). Features imported lazily."""
    from ..features.engineering import build_features
    from ..features.labels import build_labels

    if panel is None:
        from ..data.store import load_panel

        panel = load_panel(cfg)
    X, avail = build_features(panel, cfg.features)
    labels = build_labels(panel, cfg.labels)
    return panel, X, avail, labels


_LOAD = object()


def _load_fine(cfg: Config) -> Optional[MarketPanel]:
    from ..data.store import load_fine_panel

    fine = load_fine_panel(cfg)
    if fine is None and cfg.data.source != "synthetic":
        log.warning("no %s data for the market map / forecast: falling back to main-timeframe bars",
                    cfg.market_map.fine_timeframe)
    return fine


def prepare_maps(cfg: Config, panel: MarketPanel, fine=_LOAD) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Market map (T, A, bins, C) float16 + ok (T, A), or None when ``market_map.enabled`` is off."""
    if not cfg.market_map.enabled:
        return None
    from ..features.market_map import build_market_map_cached

    fine = _load_fine(cfg) if fine is _LOAD else fine
    return build_market_map_cached(cfg, panel, fine)


def prepare_future(cfg: Config, panel: MarketPanel, fine=_LOAD) -> Optional[dict]:
    """Forecast targets (see ``features.future_map``), or None when ``market_map.forecast`` is off."""
    if not cfg.market_map.forecast:
        return None
    from ..features.future_map import build_future_targets_cached

    fine = _load_fine(cfg) if fine is _LOAD else fine
    return build_future_targets_cached(cfg, panel, fine)


def prepare_all(cfg: Config, panel: Optional[MarketPanel] = None) -> tuple:
    """(panel, X, avail, labels[, maps[, future]]); ``ok`` of the map is ANDed into avail.

    The tuple has 4 items without map/forecast, 5 with the map, 6 with the forecast targets
    (maps is None there when the map is disabled). The forecast ``ok`` is NOT ANDed into avail."""
    panel, X, avail, labels = prepare_arrays(cfg, panel)
    need = cfg.market_map.enabled or cfg.market_map.forecast
    fine = _load_fine(cfg) if need else None
    mk = prepare_maps(cfg, panel, fine)
    fut = prepare_future(cfg, panel, fine)
    if mk is not None:
        M, ok = mk
        avail = np.asarray(avail, bool) & np.asarray(ok, bool)
    if fut is not None:
        return panel, X, avail, labels, (None if mk is None else M), fut
    return (panel, X, avail, labels) if mk is None else (panel, X, avail, labels, M)


def _unpack(arrays: tuple):
    """4/5/6-tuple of ``prepare_all`` -> always 6 values (maps / future may be None)."""
    return (*arrays, *([None] * (6 - len(arrays))))


# --------------------------------------------------------------------------- normaliser
def fit_normaliser(X: np.ndarray, avail: np.ndarray, t_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rows = X[t_idx][avail[t_idx].astype(bool)].astype(np.float64)
    if len(rows) > NORM_MAX_SAMPLES:
        rows = rows[np.random.default_rng(0).choice(len(rows), NORM_MAX_SAMPLES, replace=False)]
    if len(rows) == 0:
        return np.zeros(X.shape[2], np.float32), np.ones(X.shape[2], np.float32)
    mu = np.nanmean(rows, axis=0)
    sd = np.nanstd(rows, axis=0)
    return mu.astype(np.float32), np.maximum(sd, 1e-6).astype(np.float32)


def apply_normaliser(X: np.ndarray, mean: np.ndarray, std: np.ndarray, clip: float) -> np.ndarray:
    out = (np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0) - mean) / std
    return np.clip(out, -clip, clip).astype(np.float32, copy=False)


# --------------------------------------------------------------------------- loss / eval
def _masked_ce(logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, smoothing: float) -> torch.Tensor:
    ce = F.cross_entropy(logits.reshape(-1, 3), y.reshape(-1), reduction="none", label_smoothing=smoothing)
    m = mask.reshape(-1).float()
    return (ce * m).sum() / m.sum().clamp_min(1.0)


def compute_loss(out: dict, batch: dict, cfg: Config, smoothing: Optional[float] = None) -> torch.Tensor:
    tc = cfg.train
    sm = tc.label_smoothing if smoothing is None else smoothing
    m = batch["label_mask"]
    loss = _masked_ce(out["long_logits"], batch["y_long"], m, sm) + _masked_ce(
        out["short_logits"], batch["y_short"], m, sm)
    if tc.reg_loss_weight > 0:
        hi = cfg.labels.tp_r + REG_CLIP_HI_PAD
        mf = m.float()
        den = mf.sum().clamp_min(1.0)
        for s in ("long", "short"):
            tgt = batch[f"r_{s}"].clamp(REG_CLIP_LO, hi)
            loss = loss + tc.reg_loss_weight * (F.smooth_l1_loss(out[f"{s}_r"], tgt, reduction="none") * mf).sum() / den
    if has_forecast(out) and "fut_mask" in batch:
        loss = loss + cfg.market_map.forecast_weight * forecast_loss(out, batch, cfg)
    return loss


def forecast_loss(out: dict, batch: dict, cfg: Config) -> torch.Tensor:
    """Touch BCE (mean over bins) + occupancy cross-entropy, averaged over the forecast-masked (B, A).
    Reach kind: Gaussian NLL of log(reach + eps) per side (mean over the two sides)."""
    if is_reach(out):
        mu, ls = out["reach_mu"], out["reach_logsig"]
        y = torch.stack([reach_target(batch["reach_up"]), reach_target(batch["reach_dn"])], dim=-1).to(mu.dtype)
        nll = (ls + 0.5 * ((y - mu) / ls.exp()) ** 2).mean(-1)  # constant 0.5 log(2 pi) omitted
        fm = batch["fut_mask"].to(mu.dtype)
        return (nll * fm).sum() / fm.sum().clamp_min(1.0)
    tl = out["touch_logits"]
    off = torch.as_tensor(bin_offsets_atr(cfg.market_map), dtype=tl.dtype, device=tl.device)
    if off.shape[0] != tl.shape[-1]:
        raise ValueError(f"model has {tl.shape[-1]} forecast bins but market_map.bins={off.shape[0]}")
    ru, rd = batch["reach_up"].unsqueeze(-1), batch["reach_dn"].unsqueeze(-1)
    tgt = ((off <= ru) & (off >= -rd)).to(tl.dtype)
    touch = F.binary_cross_entropy_with_logits(tl, tgt, reduction="none").mean(-1)
    occ = -(batch["occ"] * F.log_softmax(out["occ_logits"], dim=-1)).sum(-1)
    fm = batch["fut_mask"].to(tl.dtype)
    return ((touch + occ) * fm).sum() / fm.sum().clamp_min(1.0)


_TRADE_KEYS = ("asset_mask", "label_mask", "y_long", "y_short", "r_long", "r_short")
_FUT_KEYS = ("reach_up", "reach_dn", "occ", "fut_mask")


@torch.inference_mode()
def _collect(model: torch.nn.Module, ds: WindowDataset, device, batch_size: int,
             map_override: Optional[np.ndarray] = None) -> dict[str, torch.Tensor]:
    """Temperature-free logits (+ forecast logits / targets when present) over ``ds`` in its own order.
    ``map_override`` (len(ds), A, bins, C) replaces the dataset's maps (permutation importance)."""
    model.eval()
    keys = ["long_logits", "short_logits", "long_r", "short_r"]
    acc: dict[str, list] = {k: [] for k in keys + list(_TRADE_KEYS)}
    off = 0
    for b in ds.iter_batches(batch_size):
        if map_override is not None:
            mp = torch.from_numpy(np.nan_to_num(map_override[off:off + len(b["t"])].astype(np.float32))).to(device)
        else:
            mp = b["map"].to(device) if "map" in b else None
        off += len(b["t"])
        out = model(b["x"].to(device), b["asset_mask"].to(device), mp)
        for k in keys + [k for k in ("touch_logits", "occ_logits", "reach_mu", "reach_logsig") if k in out]:
            acc.setdefault(k, []).append(out[k].float().cpu())
        for k in _TRADE_KEYS + tuple(k for k in _FUT_KEYS if k in b):
            acc.setdefault(k, []).append(b[k])
    return {k: torch.cat(v) for k, v in acc.items()} if acc["long_r"] else {}


def _val_stats(c: dict, cfg: Config) -> dict:
    if not c:
        return {"loss": float("nan"), "acc": float("nan"), "top_decile_ev": float("nan")}
    m = c["label_mask"]
    batch = {k: c[k] for k in ("label_mask", "y_long", "y_short", "r_long", "r_short")}
    loss = float(compute_loss(c, batch, cfg))
    n = float(m.sum().clamp_min(1))
    acc = float((((c["long_logits"].argmax(-1) == c["y_long"]) & m).sum() + ((c["short_logits"].argmax(-1) == c["y_short"]) & m).sum()) / (2 * n))
    tp_r = cfg.labels.tp_r
    evs, rs = [], []
    for s in ("long", "short"):
        p = c[f"{s}_logits"].softmax(-1)
        evs.append((p[..., CLASS_TP] * tp_r - p[..., CLASS_SL])[m])
        rs.append(c[f"r_{s}"][m])
    ev, r = torch.cat(evs), torch.cat(rs)
    k = max(1, int(0.1 * len(ev)))
    top = ev.topk(k).indices if len(ev) else ev.long()
    return {"loss": loss, "acc": acc, "top_decile_ev": float(r[top].mean()) if len(ev) else float("nan")}


def fit_temperature(logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> float:
    """Temperature scaling: LBFGS on log T, T clamped to [0.5, 5]."""
    lg, yy = logits[mask].float(), y[mask]
    if len(yy) < 10:
        return 1.0
    lo, hi = math.log(TEMP_MIN), math.log(TEMP_MAX)
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(lg / log_t.clamp(lo, hi).exp(), yy)
        loss.backward()
        return loss

    try:
        opt.step(closure)
    except Exception:  # pragma: no cover - numerical failure => no scaling
        return 1.0
    t = float(log_t.detach().clamp(lo, hi).exp())
    return t if math.isfinite(t) else 1.0


# --------------------------------------------------------------------------- training
def train_one(cfg: Config, X: np.ndarray, avail: np.ndarray, labels: Labels, fold: Fold, seed: int,
              fixed_epochs: Optional[int] = None, maps: Optional[np.ndarray] = None,
              future: Optional[dict] = None) -> TrainedModel:
    """Train one member. With ``fixed_epochs`` run exactly that many epochs and keep the final
    weights (no early stopping); validation data is then used only for calibration/logging."""
    tc = cfg.train
    device = setup_torch(cfg)
    set_seed(seed)
    L = cfg.model.lookback
    A, Fn = X.shape[1], X.shape[2]
    mean, std = fit_normaliser(X, avail, fold.train_idx)
    Xn = apply_normaliser(X, mean, std, cfg.features.clip)
    stride = max(1, tc.sample_stride)
    use_fc = future is not None and cfg.market_map.forecast and cfg.model.kind != "linear"
    future = future if use_fc else None
    tr = WindowDataset(Xn, avail, labels, fold.train_idx[::stride], L, tc.asset_dropout, train=True, seed=seed,
                       maps=maps, future=future)
    va = WindowDataset(Xn, avail, labels, fold.val_idx[::stride], L, 0.0, train=False, maps=maps)  # trade loss only
    if len(tr) == 0:
        raise ValueError("empty training set")
    mch, mbins = (int(maps.shape[3]), int(maps.shape[2])) if maps is not None else (0, 0)
    fbins = int(future["occ"].shape[2]) - 2 if use_fc else 0
    clim_touch = clim_occ = None
    if use_fc:
        clim_touch, clim_occ = climatology(tr, cfg.market_map)
    fkind = cfg.market_map.forecast_kind if use_fc else "bins"
    model = build_model(cfg.model, Fn, A, mch, mbins, use_fc, fbins, fkind).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
    spe = tr.n_batches(tc.batch_size)
    n_epochs = int(fixed_epochs) if fixed_epochs else tc.max_epochs
    total = max(1, spe * n_epochs)

    def lr_lambda(step: int) -> float:
        if step < tc.warmup_steps:
            return (step + 1) / max(1, tc.warmup_steps)
        prog = min(1.0, (step - tc.warmup_steps) / max(1, total - tc.warmup_steps))
        return LR_FLOOR_FRAC + (1 - LR_FLOOR_FRAC) * 0.5 * (1 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    best, best_state, best_epoch, bad = float("inf"), None, 0, 0
    history: list[dict] = []
    for ep in range(1, n_epochs + 1):
        model.train()
        t0, tot, nb = time.time(), 0.0, 0
        for b in tr.iter_batches(tc.batch_size, shuffle=True):
            b = {k: v.to(device) for k, v in b.items()}
            out = model(b["x"], b["asset_mask"], b.get("map"))
            loss = compute_loss(out, b, cfg)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
            opt.step()
            sched.step()
            tot += float(loss.detach())
            nb += 1
        vs = _val_stats(_collect(model, va, device, tc.batch_size * 2), cfg)
        rec = {"epoch": ep, "train_loss": tot / max(nb, 1), "val_loss": vs["loss"], "val_acc": vs["acc"],
               "val_top_decile_ev": vs["top_decile_ev"], "sec": time.time() - t0}
        history.append(rec)
        log.info("ep %02d train %.4f val %.4f acc %.3f top10%%EV %.3f (%.1fs)", ep, rec["train_loss"],
                 rec["val_loss"], rec["val_acc"], rec["val_top_decile_ev"], rec["sec"])
        v = vs["loss"] if math.isfinite(vs["loss"]) else rec["train_loss"]
        if fixed_epochs:
            best, best_epoch = v, ep  # keep the last weights
            continue
        if v < best - 1e-6:
            best, best_epoch, bad = v, ep, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= tc.patience:
                log.info("early stop at epoch %d (best %d)", ep, best_epoch)
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    c = _collect(model, va, device, tc.batch_size * 2)
    tl = tsh = 1.0
    if c:
        tl = fit_temperature(c["long_logits"], c["y_long"], c["label_mask"])
        tsh = fit_temperature(c["short_logits"], c["y_short"], c["label_mask"])
    vm = _val_stats(c, cfg)
    lam_t = lam_o = 1.0
    if use_fc and cfg.market_map.forecast_calibrate:
        vf = WindowDataset(Xn, avail, labels, fold.val_idx[::stride], L, 0.0, train=False, maps=maps, future=future)
        cf = _collect(model, vf, device, tc.batch_size * 2)
        if cf and has_forecast(cf):
            lam_t, lam_o = fit_forecast_lambdas(cf, cfg.market_map, clim_touch, clim_occ)
        vm.update(forecast_lambda_touch=lam_t, forecast_lambda_occ=lam_o)
        log.info("forecast calibration (validation): lambda_touch %.2f lambda_occ %.2f", lam_t, lam_o)
    vm.update(temp_long=tl, temp_short=tsh, n_val=len(va), n_train=len(tr))
    return TrainedModel(
        state_dict={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        norm_mean=mean, norm_std=std, temp_long=tl, temp_short=tsh, history=history,
        best_epoch=best_epoch, val_metrics=vm, n_features=Fn, n_assets=A, clip=cfg.features.clip,
        model_cfg=cfg.model.model_dump(), map_channels=mch, map_bins=mbins,
        forecast=use_fc, forecast_bins=fbins, clim_touch=clim_touch, clim_occ=clim_occ,
        forecast_kind=fkind, lambda_touch=lam_t, lambda_occ=lam_o,
    )


def fit_forecast_lambdas(c: dict, mcfg, clim_touch, clim_occ) -> tuple[float, float]:
    """(lambda_touch, lambda_occ) fitted on a collected validation set (masked by ``fut_mask``).
    lambda_occ is 1.0 for the reach kind (no occupancy output)."""
    if int(c["fut_mask"].sum()) < MIN_CALIB_ROWS:
        return 1.0, 1.0
    P, Y, Q, T = _forecast_core(c, mcfg, None, None)
    lam_t = fit_lambda_touch(P, Y, clim_touch)
    lam_o = fit_lambda_occ(Q, T, clim_occ) if Q is not None else 1.0
    return lam_t, lam_o


def climatology(ds: WindowDataset, mcfg) -> tuple[np.ndarray, np.ndarray]:
    """Train-split base rates: per-bin touch frequency (bins,) and mean occupancy (bins + 2,)."""
    fut, t = ds.future, ds.t
    bins = int(fut["occ"].shape[2]) - 2
    m = ds.fm[t]
    if not m.any():
        return np.full(bins, 0.5, np.float32), np.full(bins + 2, 1.0 / (bins + 2), np.float32)
    touch = touch_targets(fut["reach_up"][t][m], fut["reach_dn"][t][m], bin_offsets_atr(mcfg)).mean(0)
    occ = fut["occ"][t][m].astype(np.float64).mean(0)
    return touch.astype(np.float32), (occ / max(occ.sum(), 1e-12)).astype(np.float32)


def module_from_trained(tm: TrainedModel, device=None) -> torch.nn.Module:
    from ..config import ModelConfig

    m = build_model(ModelConfig(**tm.model_cfg), tm.n_features, tm.n_assets, tm.map_channels, tm.map_bins,
                    tm.forecast, tm.forecast_bins, tm.forecast_kind)
    m.load_state_dict(tm.state_dict)
    return m.to(device or "cpu").eval()


# --------------------------------------------------------------------------- inference
def predict_arrays(models: list[TrainedModel], X: np.ndarray, avail: np.ndarray, t_indices: np.ndarray,
                   lookback: int, device=None, batch_size: int = 256, maps: Optional[np.ndarray] = None,
                   forecast_out: Optional[dict] = None, map_cfg=None):
    """Ensemble prediction -> (p_long (n,A,3), p_short (n,A,3), r_long (n,A), r_short (n,A)).

    Rows follow ``t_indices``; NaN where the asset is masked (or t is unusable). If ``forecast_out`` is a
    dict and the models have the forecast head it receives ``touch`` (n,A,bins) and ``occ`` (n,A,bins+2)
    probabilities (ensemble mean of the validation-calibrated per-member forecasts, NaN where masked; no
    ``occ`` for the reach kind). ``map_cfg`` (the price grid) is needed for that."""
    device = device or torch.device("cpu")
    t_indices = np.asarray(t_indices, dtype=np.int64)
    n, A = len(t_indices), X.shape[1]
    pl = np.full((n, A, 3), np.nan, np.float32)
    ps, rl, rs = pl.copy(), np.full((n, A), np.nan, np.float32), np.full((n, A), np.nan, np.float32)
    if n == 0 or not models:
        return pl, ps, rl, rs
    order = np.argsort(t_indices, kind="stable")
    sorted_t = t_indices[order]
    acc = None
    ds = None
    for tm in models:
        Xn = apply_normaliser(X, tm.norm_mean, tm.norm_std, tm.clip)
        ds = WindowDataset(Xn, avail, None, t_indices, lookback, maps=maps if tm.map_channels > 0 else None)
        net = module_from_trained(tm, device)
        outs = {"pl": [], "ps": [], "rl": [], "rs": []}
        if forecast_out is not None and tm.forecast:
            outs["tp"] = []
            if tm.forecast_kind != "reach":
                outs["op"] = []
            if map_cfg is None:
                raise ValueError("predict_arrays needs map_cfg to return forecasts")
            off = bin_offsets_atr(map_cfg)
        with torch.inference_mode():
            for b in ds.iter_batches(batch_size):
                o = net(b["x"].to(device), b["asset_mask"].to(device),
                        b["map"].to(device) if "map" in b else None)
                outs["pl"].append((o["long_logits"].float() / tm.temp_long).softmax(-1).cpu())
                outs["ps"].append((o["short_logits"].float() / tm.temp_short).softmax(-1).cpu())
                outs["rl"].append(o["long_r"].float().cpu())
                outs["rs"].append(o["short_r"].float().cpu())
                if "tp" in outs:
                    tp_, op_ = forecast_probs(o, off, tm.lambda_touch, tm.lambda_occ, tm.clim_touch, tm.clim_occ)
                    outs["tp"].append(tp_.cpu())
                    if op_ is not None:
                        outs["op"].append(op_.cpu())
        cur = {k: torch.cat(v).numpy() for k, v in outs.items()} if outs["pl"] else None
        if cur is None:
            return pl, ps, rl, rs
        acc = cur if acc is None else {k: acc[k] + cur[k] for k in acc if k in cur}
    k = len(models)
    pos = order[np.searchsorted(sorted_t, ds.t)]
    am = ds.am[ds.t]
    for src, dst in (("pl", pl), ("ps", ps), ("rl", rl), ("rs", rs)):
        v = acc[src] / k
        v = np.where(am[..., None] if v.ndim == 3 else am, v, np.nan)
        dst[pos] = v
    if forecast_out is not None and "tp" in acc:
        for src, name in (("tp", "touch"), ("op", "occ")):
            if src not in acc:
                continue
            v = np.where(am[..., None], acc[src] / k, np.nan).astype(np.float32)
            full = np.full((n,) + v.shape[1:], np.nan, np.float32)
            full[pos] = v
            forecast_out[name] = full
    return pl, ps, rl, rs


# --------------------------------------------------------------------------- OOS statistics
def trade_stats(cfg: Config, p_long, p_short, r_long, r_short, labels: Labels, close: np.ndarray,
                t_idx: np.ndarray) -> dict:
    """Count / mean net R of trades passing the strategy filters (gross label R minus cost in R)."""
    c, st, lb = cfg.costs, cfg.strategy, cfg.labels
    atr = labels.atr[t_idx]
    sd = lb.sl_atr_mult * atr
    with np.errstate(invalid="ignore", divide="ignore"):
        cost = ((c.taker_fee + c.slippage) + (c.taker_fee + c.slippage + c.stop_slippage)) * close[t_idx] / sd
    tp_r = lb.tp_r
    res = {}
    for side, p, r, gross, cls in (("long", p_long, r_long, labels.long_r[t_idx], None),
                                   ("short", p_short, r_short, labels.short_r[t_idx], None)):
        ev_c = p[..., CLASS_TP] * tp_r - p[..., CLASS_SL] - cost
        ev_r = r - cost
        ev = ev_c if st.ev_source == "cls" else ev_r if st.ev_source == "reg" else 0.5 * (ev_c + ev_r)
        ok = np.isfinite(ev) & (labels.valid[t_idx]) & np.isfinite(gross) & np.isfinite(cost) & (cost > 0)
        if (side == "long" and not st.allow_long) or (side == "short" and not st.allow_short):
            ok &= False
        res[side] = (np.where(ok, ev, -np.inf), p[..., CLASS_TP], gross - cost)
    use_long = res["long"][0] >= res["short"][0]
    ev = np.where(use_long, res["long"][0], res["short"][0])
    ptp = np.where(use_long, res["long"][1], res["short"][1])
    net = np.where(use_long, res["long"][2], res["short"][2])
    sel = np.isfinite(ev) & (ev >= st.min_ev_r) & (ptp >= st.min_p_tp)
    n = int(sel.sum())
    return {"n_trades": n, "mean_net_r": float(net[sel].mean()) if n else None,
            "total_net_r": float(net[sel].sum()) if n else 0.0}


def _oos_metrics(cfg: Config, labels: Labels, panel: MarketPanel, t_idx: np.ndarray, pl, ps, rl, rs) -> dict:
    out: dict = {}
    nll, acc, cnt = 0.0, 0.0, 0
    for s, p, cls in (("long", pl, labels.long_cls[t_idx]), ("short", ps, labels.short_cls[t_idx])):
        ok = np.isfinite(p).all(-1) & (cls >= 0)
        if ok.any():
            pp, yy = p[ok], cls[ok]
            nll += float(-np.log(np.clip(pp[np.arange(len(yy)), yy], 1e-9, 1)).sum())
            acc += float((pp.argmax(-1) == yy).sum())
            cnt += len(yy)
            out[f"{s}_mean_p_tp"] = float(pp[:, CLASS_TP].mean())
            out[f"{s}_actual_tp_rate"] = float((yy == CLASS_TP).mean())
    out["test_loss"] = nll / cnt if cnt else None
    out["test_acc"] = acc / cnt if cnt else None
    out["n_test_samples"] = int(cnt // 2) if cnt else 0
    out["trades"] = trade_stats(cfg, pl, ps, rl, rs, labels, panel.close, t_idx)
    return out


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return float(o) if math.isfinite(float(o)) else None
    if isinstance(o, np.integer):
        return int(o)
    return o


# --------------------------------------------------------------------------- forecast skill / importance
NEAR_ATR = 3.0
AUC_KS = (1, 2, 3)


def auc_score(p: np.ndarray, y: np.ndarray) -> float:
    """ROC AUC via average ranks (ties handled); NaN when one class is missing."""
    y = np.asarray(y, bool)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    _, inv, cnt = np.unique(p, return_inverse=True, return_counts=True)
    last = np.cumsum(cnt)
    ranks = (last - (cnt - 1) / 2.0)[inv]  # average 1-based rank of every tie group
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or a.std() < 1e-12 or b.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _forecast_core(c: dict, mcfg, clim_touch, clim_occ, lam_touch: float = 1.0, lam_occ: float = 1.0):
    """Masked flat arrays: P (m, bins) touch prob, Y (m, bins) touch target, Q (m, bins + 2) occupancy prob and
    T the occupancy target (Q, T None for the reach kind). Probabilities are calibrated with the lambdas
    (1.0 = raw model output)."""
    m = c["fut_mask"]
    off = bin_offsets_atr(mcfg)
    sel = {k: v[m] for k, v in c.items() if k in ("touch_logits", "occ_logits", "reach_mu", "reach_logsig")}
    P, Q = forecast_probs(sel, off, lam_touch, lam_occ, clim_touch, clim_occ)
    Y = touch_targets(c["reach_up"][m].numpy(), c["reach_dn"][m].numpy(), off).astype(np.float64)
    T = None if Q is None else c["occ"][m].double().numpy()
    return P.double().numpy(), Y, None if Q is None else Q.double().numpy(), T


def _brier_bss(P: np.ndarray, Y: np.ndarray, ct: np.ndarray, near: np.ndarray) -> tuple[float, float, float, float]:
    b, bc = float(((P - Y) ** 2).mean()), float(((ct - Y) ** 2).mean())
    bn, bcn = float(((P - Y)[:, near] ** 2).mean()), float(((ct - Y)[:, near] ** 2).mean())
    return b, bc, 1 - b / bc if bc > 0 else float("nan"), 1 - bn / bcn if bcn > 0 else float("nan")


def _occ_ce(Q: np.ndarray, T: np.ndarray) -> float:
    return float((-(T * np.log(np.clip(Q, 1e-9, None))).sum(-1)).mean())


def forecast_metrics(c: dict, mcfg, clim_touch: np.ndarray, clim_occ: np.ndarray, lam_touch: float = 1.0,
                     lam_occ: float = 1.0) -> dict:
    """OOS skill of the forecast head on a collected test set (masked by ``fut_mask``).

    Headline numbers use the calibrated probabilities (lambda shrink toward the climatology); the
    uncalibrated ones are reported as ``touch_bss_raw``, ``touch_bss_near_raw``, ``occ_skill_raw``.
    The reach kind has no occupancy output (no ``occ_*`` keys)."""
    off = bin_offsets_atr(mcfg)
    m = c["fut_mask"]
    n = int(m.sum())
    out: dict = {"n": n}
    if n == 0:
        return out
    P, Y, Q, T = _forecast_core(c, mcfg, clim_touch, clim_occ, lam_touch, lam_occ)
    P0, _, Q0, _ = _forecast_core(c, mcfg, clim_touch, clim_occ)
    ct = np.asarray(clim_touch, np.float64)[None, :]
    near = np.abs(off) <= NEAR_ATR
    b, bc, bss, bssn = _brier_bss(P, Y, ct, near)
    _, _, bss0, bssn0 = _brier_bss(P0, Y, ct, near)
    out.update(touch_brier=b, touch_brier_clim=bc, touch_bss=bss, touch_bss_near=bssn,
               touch_bss_raw=bss0, touch_bss_near_raw=bssn0, lambda_touch=float(lam_touch))
    if Q is not None:
        co = np.clip(np.asarray(clim_occ, np.float64), 1e-6, None)
        co = co / co.sum()
        ce, ce0, ce_c = _occ_ce(Q, T), _occ_ce(Q0, T), _occ_ce(np.broadcast_to(co, T.shape), T)
        out.update(occ_ce=ce, occ_ce_clim=ce_c, occ_skill=1 - ce / ce_c, occ_skill_raw=1 - ce0 / ce_c,
                   lambda_occ=float(lam_occ))
    for k in AUC_KS:
        ju, jd = int(np.argmin(np.abs(off - k))), int(np.argmin(np.abs(off + k)))
        out[f"auc_up{k}"] = auc_score(P[:, ju], Y[:, ju])
        out[f"auc_dn{k}"] = auc_score(P[:, jd], Y[:, jd])
        out[f"dir_corr{k}"] = _corr(P[:, ju] - P[:, jd], Y[:, ju] - Y[:, jd])
    return out


def _trade_loss0(c: dict, cfg: Config) -> float:
    """Masked trade loss without label smoothing on temperature-free logits."""
    batch = {k: c[k] for k in ("label_mask", "y_long", "y_short", "r_long", "r_short")}
    return float(compute_loss({k: c[k] for k in ("long_logits", "short_logits", "long_r", "short_r")}, batch, cfg,
                              smoothing=0.0))


def permutation_importance(model: torch.nn.Module, ds: WindowDataset, device, batch_size: int, cfg: Config,
                           names: list[str], base: dict, clim_touch=None, clim_occ=None, seed: int = 0,
                           lam_touch: float = 1.0, lam_occ: float = 1.0) -> dict:
    """Shuffle each map layer (and all layers: "ALL") across the test samples of every asset and report
    the loss / Brier / occupancy-CE increase vs the unpermuted model."""
    Mt = ds.maps[ds.t]  # (n, A, bins, C)
    n, A = Mt.shape[:2]
    has_fc = has_forecast(base) and clim_touch is not None

    def stats(c: dict) -> dict:
        d = {"trade_loss": _trade_loss0(c, cfg)}
        if has_fc:
            fm = forecast_metrics(c, cfg.market_map, clim_touch, clim_occ, lam_touch, lam_occ)
            d["touch_brier"], d["occ_ce"] = fm.get("touch_brier", float("nan")), fm.get("occ_ce")
        return d

    b0 = stats(base)
    res: dict = {}
    for ci, name in enumerate(list(names) + ["ALL"]):
        rng = np.random.default_rng(seed)
        Mp = Mt.copy()
        ch = slice(None) if name == "ALL" else [ci]
        for a in range(A):
            perm = rng.permutation(n)
            Mp[:, a][..., ch] = Mt[perm, a][..., ch]
        c = _collect(model, ds, device, batch_size, map_override=Mp)
        s1 = stats(c)
        res[name] = {"d_trade_loss": s1["trade_loss"] - b0["trade_loss"]}
        if has_fc:
            res[name]["d_touch_brier"] = s1["touch_brier"] - b0["touch_brier"]
            if b0["occ_ce"] is not None:  # reach kind: no occupancy
                res[name]["d_occ_ce"] = s1["occ_ce"] - b0["occ_ce"]
    return res


def _mean_dicts(ds_: list):
    """Elementwise mean of nested numeric dicts (NaN / None ignored)."""
    ds_ = [d for d in ds_ if d is not None]
    if not ds_:
        return None
    if isinstance(ds_[0], dict):
        keys = [k for d in ds_ for k in d]
        keys = list(dict.fromkeys(keys))
        return {k: _mean_dicts([d.get(k) for d in ds_]) for k in keys}
    vals = [float(v) for v in ds_ if v is not None and math.isfinite(float(v))]
    return float(np.mean(vals)) if vals else None


def _fold_forecast_eval(cfg: Config, members: list[TrainedModel], X, avail, labels, fold: Fold, maps, future,
                        device) -> tuple[Optional[dict], Optional[dict]]:
    """(forecast metrics, permutation importance) of a fold's members on its test set (member-averaged)."""
    fcs, imps = [], []
    for tm in members:
        want_fc = tm.forecast and future is not None
        want_imp = cfg.market_map.importance and tm.map_channels > 0 and maps is not None
        if not (want_fc or want_imp):
            continue
        Xn = apply_normaliser(X, tm.norm_mean, tm.norm_std, tm.clip)
        ds = WindowDataset(Xn, avail, labels, fold.test_idx, cfg.model.lookback,
                           maps=maps if tm.map_channels > 0 else None, future=future if want_fc else None)
        if len(ds) == 0:
            continue
        net = module_from_trained(tm, device)
        bs = cfg.train.batch_size * 2
        base = _collect(net, ds, device, bs)
        if want_fc:
            fcs.append(forecast_metrics(base, cfg.market_map, tm.clim_touch, tm.clim_occ,
                                        tm.lambda_touch, tm.lambda_occ))
        if want_imp:
            from ..features.market_map import map_channel_names

            imps.append(permutation_importance(net, ds, device, bs, cfg, list(map_channel_names(cfg.market_map)),
                                               base, tm.clim_touch if want_fc else None,
                                               tm.clim_occ if want_fc else None,
                                               lam_touch=tm.lambda_touch, lam_occ=tm.lambda_occ))
    return _mean_dicts(fcs), _mean_dicts(imps)


# --------------------------------------------------------------------------- walk-forward
def run_walk_forward(cfg: Config, panel: Optional[MarketPanel] = None, arrays: Optional[tuple] = None) -> PredictionSet:
    """Purged expanding walk-forward -> OOS PredictionSet (+ artifacts). ``arrays`` may supply
    precomputed (panel, X, avail, labels[, maps]) (used by tests)."""
    panel, X, avail, labels, maps, future = _unpack(arrays if arrays is not None else prepare_all(cfg, panel))
    device = setup_torch(cfg)
    L, H = cfg.model.lookback, cfg.labels.horizon_bars
    folds = walk_forward_splits(panel.T, bars_per_day(panel.timeframe), cfg.train, H, L)
    pset = PredictionSet.empty(panel.index, panel.symbols)
    report: list[dict] = []
    fc_folds: list = []
    for k, fold in enumerate(folds):
        t0 = time.time()
        log.info("fold %d/%d: train %d val %d test %d", k + 1, len(folds), len(fold.train_idx),
                 len(fold.val_idx), len(fold.test_idx))
        members = [train_one(cfg, X, avail, labels, fold, cfg.train.seed + 1000 * k + s, maps=maps,
                             future=future)
                   for s in range(max(1, cfg.train.n_seeds))]
        pl, ps, rl, rs = predict_arrays(members, X, avail, fold.test_idx, L, device, cfg.train.batch_size * 2, maps)
        pset.p_long[fold.test_idx], pset.p_short[fold.test_idx] = pl, ps
        pset.r_long[fold.test_idx], pset.r_short[fold.test_idx] = rl, rs
        rec = {
            "fold": k,
            "train": [str(panel.index[fold.train_idx[0]]), str(panel.index[fold.train_idx[-1]])],
            "val": [str(panel.index[fold.val_idx[0]]), str(panel.index[fold.val_idx[-1]])],
            "test": [str(panel.index[fold.test_idx[0]]), str(panel.index[fold.test_idx[-1]])],
            "best_epochs": [m.best_epoch for m in members],
            "val_metrics": [m.val_metrics for m in members],
            "temps": [[m.temp_long, m.temp_short] for m in members],
            "seconds": time.time() - t0,
        }
        rec.update(_oos_metrics(cfg, labels, panel, fold.test_idx, pl, ps, rl, rs))
        fcm, imp = _fold_forecast_eval(cfg, members, X, avail, labels, fold, maps, future, device)
        if fcm is not None:
            rec["forecast"] = fcm
            fc_folds.append(fcm)
            log.info("fold %d forecast: touch BSS %s (raw %s) occ skill %s lambda %s", k, fcm.get("touch_bss"),
                     fcm.get("touch_bss_raw"), fcm.get("occ_skill"), fcm.get("lambda_touch"))
        if imp is not None:
            rec["importance"] = imp
        log.info("fold %d: test loss %s acc %s trades %s", k, rec["test_loss"], rec["test_acc"], rec["trades"])
        report.append(rec)
    pset.meta = {"kind": "walk_forward", "n_folds": len(folds), "model": cfg.model.kind,
                 "n_seeds": cfg.train.n_seeds, "lookback": L}
    if fc_folds:
        pset.meta["forecast"] = _mean_dicts(fc_folds)  # mean over folds
    pset.save(cfg.artifacts_path("oos_predictions.npz"))
    atomic_write_json(cfg.artifacts_path("wf_report.json"), _jsonable({"folds": report, "meta": pset.meta}))
    return pset


# --------------------------------------------------------------------------- final fit / persistence
def save_members(cfg: Config, members: list[TrainedModel], out_dir: Path, symbols: list[str], timeframe: str,
                 feature_names: Optional[list[str]], trained_until: str) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "version": MODEL_VERSION, "symbols": list(symbols), "timeframe": timeframe,
        "feature_names": feature_names, "n_features": members[0].n_features,
        "feature_cfg": cfg.features.model_dump(), "label_cfg": cfg.labels.model_dump(),
        "model_cfg": cfg.model.model_dump(), "trained_until": trained_until, "members": [],
    }
    mch, mbins = members[0].map_channels, members[0].map_bins
    meta["map_channels"], meta["map_bins"] = mch, mbins
    fc = bool(members[0].forecast)
    if fc:
        meta["forecast"], meta["forecast_bins"] = True, members[0].forecast_bins
        meta["forecast_kind"] = members[0].forecast_kind
        meta["forecast_lambda_touch"] = float(np.mean([m.lambda_touch for m in members]))
        meta["forecast_lambda_occ"] = float(np.mean([m.lambda_occ for m in members]))
        for key, attr in (("forecast_clim_touch", "clim_touch"), ("forecast_clim_occ", "clim_occ")):
            meta[key] = np.mean([getattr(m, attr) for m in members], axis=0).tolist()
    if mch > 0 or fc:
        meta["market_map"] = cfg.market_map.model_dump(
            exclude=None if (fc or cfg.market_map.importance) else {
                "forecast", "forecast_weight", "importance", "forecast_calibrate", "forecast_kind"})
    if mch > 0:
        try:
            from ..features.market_map import map_channel_names
            meta["map_channel_names"] = list(map_channel_names(cfg.market_map))
        except Exception:  # pragma: no cover - builder unavailable
            meta["map_channel_names"] = [f"ch{i}" for i in range(mch)]
    for k, m in enumerate(members):
        torch.save(m.state_dict, out_dir / f"member_{k}.pt")
        meta["members"].append({
            "file": f"member_{k}.pt", "norm_mean": m.norm_mean.tolist(), "norm_std": m.norm_std.tolist(),
            "temp_long": m.temp_long, "temp_short": m.temp_short, "best_epoch": m.best_epoch,
            "val_metrics": _jsonable(m.val_metrics),
            **({"lambda_touch": m.lambda_touch, "lambda_occ": m.lambda_occ} if fc else {}),
        })
    atomic_write_json(out_dir / "meta.json", meta)
    return out_dir


def final_epochs(cfg: Config) -> Optional[int]:
    """Epoch count for the deployment model (see ``TrainConfig.final_epochs``); None = early stopping.

    Early stopping on one recent validation slice is fragile in non-stationary markets: if that
    slice disagrees with the training regime it can pick a nearly untrained model. By default the
    final model is trained for the median best epoch found by the walk-forward folds instead.
    """
    fe = cfg.train.final_epochs
    if fe is not None:
        return int(fe) if fe > 0 else None
    rep = read_json(cfg.artifacts_path("wf_report.json"), default=None) or {}
    best = [int(e) for f in rep.get("folds", []) for e in (f.get("best_epochs") or []) if e]
    return max(1, int(round(float(np.median(best))))) if best else None


def train_final(cfg: Config, panel: Optional[MarketPanel] = None, arrays: Optional[tuple] = None) -> Path:
    """Fit ``n_seeds`` members on all data (val = most recent slice) -> artifacts/model/."""
    panel, X, avail, labels, maps, future = _unpack(arrays if arrays is not None else prepare_all(cfg, panel))
    fold = final_split(panel.T, bars_per_day(panel.timeframe), cfg.train, cfg.labels.horizon_bars,
                       cfg.model.lookback)
    epochs = final_epochs(cfg)
    log.info("final model: %s", f"{epochs} fixed epochs" if epochs else "early stopping on the last slice")
    members = []
    for k in range(max(1, cfg.train.n_seeds)):
        log.info("final member %d/%d", k + 1, cfg.train.n_seeds)
        members.append(train_one(cfg, X, avail, labels, fold, cfg.train.seed + 7919 * (k + 1), fixed_epochs=epochs, maps=maps,
                                  future=future))
    try:
        from ..features.engineering import feature_names
        names = feature_names(cfg.features)
    except Exception:  # pragma: no cover
        names = None
    last_val = int(fold.val_idx[-1]) if len(fold.val_idx) else panel.T - 1
    return save_members(cfg, members, cfg.artifacts_path("model"), panel.symbols, panel.timeframe, names,
                        str(panel.index[last_val]))
