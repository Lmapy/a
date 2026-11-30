"""Signal layer: costs in R, expected value, trade intents."""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

from ..config import Config, CostConfig
from ..types import CLASS_SL, CLASS_TP, Side, SymbolBar, SymbolPrediction, TradeIntent


def cost_r(entry_price: float, stop_distance: float, costs: CostConfig) -> float:
    """Conservative round-trip cost expressed in R."""
    entry = costs.taker_fee + costs.slippage
    exit_ = costs.taker_fee + costs.slippage + costs.stop_slippage
    return (entry + exit_) * entry_price / stop_distance


def expected_value(p, r_hat: float, tp_r: float, cost: float, source: str = "cls") -> float:
    """EV per trade in R after costs. ``p`` = [P(TP), P(SL), P(timeout)]."""
    cls = float(p[CLASS_TP]) * tp_r - float(p[CLASS_SL]) - cost
    reg = float(r_hat) - cost
    if source == "cls":
        return cls
    if source == "reg":
        return reg
    return 0.5 * (cls + reg)


def side_intent(ts, symbol: str, side: Side, bar: SymbolBar, pred: SymbolPrediction,
                cfg: Config) -> Optional[TradeIntent]:
    """Intent for one side of one symbol (no EV filtering). None if inputs unusable."""
    price, atr = bar.close, bar.atr
    if not (math.isfinite(price) and math.isfinite(atr) and price > 0 and atr > 0):
        return None
    sd = cfg.labels.sl_atr_mult * atr
    td = cfg.labels.tp_atr_mult * atr
    p = pred.p_long if side is Side.LONG else pred.p_short
    r_hat = pred.r_long if side is Side.LONG else pred.r_short
    if not (np.isfinite(p).all() and math.isfinite(r_hat)):
        return None
    c = cost_r(price, sd, cfg.costs)
    ev = expected_value(p, r_hat, td / sd, c, cfg.strategy.ev_source)
    return TradeIntent(ts=ts, symbol=symbol, side=side, ev_r=ev, p_tp=float(p[CLASS_TP]),
                       p_sl=float(p[CLASS_SL]), entry_price=float(price), stop_distance=sd,
                       tp_distance=td, atr=float(atr), cost_r=c)


def generate_intents(ts, bars: dict[str, SymbolBar], preds: dict[str, SymbolPrediction],
                     cfg: Config, relaxed: bool = False) -> list[TradeIntent]:
    st, allowed = cfg.strategy, cfg.firm.allowed_symbols
    out: list[TradeIntent] = []
    for sym, pred in preds.items():
        bar = bars.get(sym)
        if bar is None or (allowed and sym not in allowed):
            continue
        cands = []
        if st.allow_long:
            cands.append(side_intent(ts, sym, Side.LONG, bar, pred, cfg))
        if st.allow_short:
            cands.append(side_intent(ts, sym, Side.SHORT, bar, pred, cfg))
        cands = [c for c in cands if c is not None]
        if not cands:
            continue
        best = max(cands, key=lambda i: i.ev_r)
        if not relaxed and not (best.ev_r >= st.min_ev_r and best.p_tp >= st.min_p_tp):
            continue
        out.append(best)
    out.sort(key=lambda i: i.ev_r, reverse=True)
    return out
