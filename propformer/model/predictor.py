"""Inference wrapper used by live trading and backtests (DESIGN 5.5)."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch

from ..config import FeatureConfig, LabelConfig, ModelConfig
from ..types import MarketPanel, PredictionSet, SymbolPrediction
from ..utils import read_json, resolve_device
from .train import TrainedModel, predict_arrays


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
                clip=meta["feature_cfg"]["clip"], model_cfg=meta["model_cfg"]))
        return cls(members, meta["symbols"], meta["timeframe"], FeatureConfig(**fcfg),
                   LabelConfig(**meta["label_cfg"]), mcfg, meta, device)

    # ------------------------------------------------------------------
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

    def predict_panel(self, panel: MarketPanel) -> PredictionSet:
        """Predictions for every bar with a full lookback; symbols in the MODEL's order."""
        p, X, avail = self._arrays(panel)
        out = PredictionSet.empty(p.index, p.symbols)
        t = np.arange(self.lookback - 1, p.T)
        if len(t):
            pl, ps, rl, rs = predict_arrays(self.members, X, avail, t, self.lookback, self.device, self.batch_size)
            out.p_long[t], out.p_short[t], out.r_long[t], out.r_short[t] = pl, ps, rl, rs
        out.meta = {"kind": "predictor", "trained_until": self.meta.get("trained_until")}
        return out

    def predict_last(self, panel: MarketPanel) -> dict[str, SymbolPrediction]:
        """Predictions for the last bar of ``panel`` (only symbols with a valid window)."""
        p, X, avail = self._arrays(panel.tail(self.required_history))
        if p.T < self.lookback:
            return {}
        t = np.array([p.T - 1])
        pl, ps, rl, rs = predict_arrays(self.members, X, avail, t, self.lookback, self.device, 1)
        res = {}
        for a, s in enumerate(p.symbols):
            if np.isfinite(pl[0, a]).all() and np.isfinite(ps[0, a]).all():
                res[s] = SymbolPrediction(pl[0, a].astype(np.float64), ps[0, a].astype(np.float64),
                                          float(np.nan_to_num(rl[0, a])), float(np.nan_to_num(rs[0, a])))
        return res
