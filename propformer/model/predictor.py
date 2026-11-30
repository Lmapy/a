"""Inference wrapper used by live trading and backtests (DESIGN 5.5)."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch

from ..config import FeatureConfig, LabelConfig, MapConfig, ModelConfig
from ..types import MarketPanel, PredictionSet, SymbolPrediction
from ..utils import get_logger, read_json, resolve_device
from .train import TrainedModel, predict_arrays

log = get_logger(__name__)


class Predictor:
    def __init__(self, members: list[TrainedModel], symbols: list[str], timeframe: str, feature_cfg: FeatureConfig,
                 label_cfg: LabelConfig, model_cfg: ModelConfig, meta: Optional[dict] = None, device: str = "cpu"):
        self.members, self.symbols, self.timeframe = members, list(symbols), timeframe
        self.feature_cfg, self.label_cfg, self.model_cfg = feature_cfg, label_cfg, model_cfg
        self.lookback = model_cfg.lookback
        self.meta = meta or {}
        self.device = resolve_device(device)
        self.required_history = (self.lookback + feature_cfg.regime_window + feature_cfg.vol_window + 24)
        self.batch_size = 256
        self.map_cfg: Optional[MapConfig] = None
        if self.meta.get("market_map"):
            self.map_cfg = MapConfig(**self.meta["market_map"])
        self._warned_fine = False

    @classmethod
    def load(cls, model_dir: str | Path, device: str = "cpu") -> "Predictor":
        d = Path(model_dir)
        meta = read_json(d / "meta.json")
        if meta is None:
            raise FileNotFoundError(f"no model found in {d} (run `propformer train` first)")
        mcfg = ModelConfig(**meta["model_cfg"])
        fcfg = dict(meta["feature_cfg"])
        fcfg.setdefault("structure", False)  # models saved before structure features existed
        members = []
        for m in meta["members"]:
            members.append(TrainedModel(
                state_dict=torch.load(d / m["file"], map_location="cpu"),
                norm_mean=np.asarray(m["norm_mean"], np.float32), norm_std=np.asarray(m["norm_std"], np.float32),
                temp_long=m["temp_long"], temp_short=m["temp_short"], best_epoch=m.get("best_epoch", 0),
                n_features=meta["n_features"], n_assets=len(meta["symbols"]),
                clip=meta["feature_cfg"]["clip"], model_cfg=meta["model_cfg"],
                map_channels=int(meta.get("map_channels", 0) or 0), map_bins=int(meta.get("map_bins", 0) or 0),
                forecast=bool(meta.get("forecast", False)), forecast_bins=int(meta.get("forecast_bins", 0) or 0),
                forecast_kind=str(meta.get("forecast_kind", "bins")),  # old models: bins head, uncalibrated
                lambda_touch=float(m.get("lambda_touch", meta.get("forecast_lambda_touch", 1.0))),
                lambda_occ=float(m.get("lambda_occ", meta.get("forecast_lambda_occ", 1.0))),
                clim_touch=None if "forecast_clim_touch" not in meta else np.asarray(meta["forecast_clim_touch"], np.float32),
                clim_occ=None if "forecast_clim_occ" not in meta else np.asarray(meta["forecast_clim_occ"], np.float32)))
        return cls(members, meta["symbols"], meta["timeframe"], FeatureConfig(**fcfg),
                   LabelConfig(**meta["label_cfg"]), mcfg, meta, device)

    @property
    def uses_map(self) -> bool:
        return bool(self.members) and self.members[0].map_channels > 0 and self.map_cfg is not None

    @property
    def uses_forecast(self) -> bool:
        return bool(self.members) and bool(self.members[0].forecast)

    # ------------------------------------------------------------------
    def _maps(self, p: MarketPanel, fine: Optional[MarketPanel], t: np.ndarray, avail: np.ndarray):
        """Map array (T, A, bins, C) filled at ``t`` only, and avail with the map's ``ok`` ANDed in."""
        from ..features.market_map import build_market_map

        if fine is None and not self._warned_fine:
            log.warning("model reads the market map but no %s data was supplied: using main-timeframe bars",
                        self.map_cfg.fine_timeframe)
            self._warned_fine = True
        fp = self._align(fine) if fine is not None else None
        M, ok = build_market_map(p, fp, self.map_cfg, self.label_cfg.atr_period, t_indices=t)
        M, ok = np.asarray(M), np.asarray(ok, bool)
        full = np.zeros((p.T, p.A, M.shape[2], M.shape[3]), dtype=M.dtype)
        okf = np.ones((p.T, p.A), bool)  # only the requested bars have a map; window history stays available
        if len(M) == len(t):
            full[t], okf[t] = M, ok
        else:  # builder returned every bar
            full, okf = M, ok
        return full, np.asarray(avail, bool) & okf

    def _align(self, panel: MarketPanel) -> MarketPanel:
        """Panel with exactly the model's symbols in model order; missing symbols are all-NaN."""
        T = panel.T
        cols = {n: np.full((T, len(self.symbols)), np.nan) for n in ("open", "high", "low", "close", "volume")}
        fund = np.zeros((T, len(self.symbols)))
        for j, s in enumerate(self.symbols):
            if s in panel.symbols:
                i = panel.sym_idx(s)
                for n in cols:
                    cols[n][:, j] = getattr(panel, n)[:, i]
                fund[:, j] = panel.funding[:, i]
        return MarketPanel(index=panel.index, symbols=list(self.symbols), timeframe=panel.timeframe,
                           funding=fund, **cols)

    def _arrays(self, panel: MarketPanel):
        from ..features.engineering import build_features

        p = self._align(panel)
        X, avail = build_features(p, self.feature_cfg)
        nf = self.meta.get("n_features")
        if nf is not None and X.shape[-1] != nf:
            raise ValueError(f"feature mismatch: model expects {nf} features but the stored feature config "
                             f"(structure={self.feature_cfg.structure}) produces {X.shape[-1]}")
        avail = np.asarray(avail, bool) & p.valid()
        return p, np.nan_to_num(np.asarray(X, np.float32)), avail

    def predict_panel(self, panel: MarketPanel, fine: Optional[MarketPanel] = None) -> PredictionSet:
        """Predictions for every bar with a full lookback; symbols in the MODEL's order."""
        p, X, avail = self._arrays(panel)
        out = PredictionSet.empty(p.index, p.symbols)
        t = np.arange(self.lookback - 1, p.T)
        maps = None
        if len(t) and self.uses_map:
            maps, avail = self._maps(p, fine, t, avail)
        if len(t):
            pl, ps, rl, rs = predict_arrays(self.members, X, avail, t, self.lookback, self.device, self.batch_size,
                                            maps)
            out.p_long[t], out.p_short[t], out.r_long[t], out.r_short[t] = pl, ps, rl, rs
        out.meta = {"kind": "predictor", "trained_until": self.meta.get("trained_until")}
        return out

    def predict_last(self, panel: MarketPanel, fine: Optional[MarketPanel] = None) -> dict[str, SymbolPrediction]:
        """Predictions for the last bar of ``panel`` (only symbols with a valid window)."""
        p, X, avail = self._arrays(panel.tail(self.required_history))
        if p.T < self.lookback:
            return {}
        t = np.array([p.T - 1])
        maps = None
        if self.uses_map:
            maps, avail = self._maps(p, fine, t, avail)
        fc: Optional[dict] = {} if self.uses_forecast else None
        pl, ps, rl, rs = predict_arrays(self.members, X, avail, t, self.lookback, self.device, 1, maps,
                                        forecast_out=fc, map_cfg=self.map_cfg)
        res = {}
        for a, s in enumerate(p.symbols):
            if np.isfinite(pl[0, a]).all() and np.isfinite(ps[0, a]).all():
                res[s] = SymbolPrediction(pl[0, a].astype(np.float64), ps[0, a].astype(np.float64),
                                          float(np.nan_to_num(rl[0, a])), float(np.nan_to_num(rs[0, a])))
                if fc and "touch" in fc:  # forecast head: P(touch) per bin (bins,), occupancy (bins + 2,)
                    res[s].touch = fc["touch"][0, a].astype(np.float64)
                    if "occ" in fc:  # not for the reach kind
                        res[s].occ = fc["occ"][0, a].astype(np.float64)
        return res
