"""Prop-aware position sizing."""
from __future__ import annotations

import math
from typing import Mapping

import numpy as np

from ..config import Config
from ..types import Position, TradeIntent


class PropRiskSizer:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg

    def size(self, intent: TradeIntent, equity: float, rules, guard, positions,
             prices: Mapping[str, float], post_target: bool = False) -> tuple[float, float]:
        """Return ``(qty, risk_amount)``; ``(0, 0)`` means no trade."""
        r, firm, taker = self.cfg.risk, self.cfg.firm, self.cfg.costs.taker_fee
        if isinstance(positions, Mapping):
            positions = list(positions.values())
        positions = list(positions or [])
        sd, entry = intent.stop_distance, intent.entry_price
        if not (math.isfinite(equity) and math.isfinite(sd) and math.isfinite(entry)
                and sd > 0 and entry > 0 and equity > 0):
            return 0.0, 0.0
        I = rules.initial_balance
        # 1. base risk %
        if post_target:
            pct = r.micro_risk_pct
        elif r.mode == "funded":
            pct = r.funded_risk_pct
        else:
            pct = r.base_risk_pct
        # 2. drawdown scaling
        scale = 1.0
        if not post_target:
            headroom = equity - guard.internal_floors(rules)[1]
            if headroom <= 0:
                return 0.0, 0.0
            full = r.max_loss_buffer * rules.max_loss_amount()
            if full <= 0:
                return 0.0, 0.0
            scale = float(np.clip((headroom / full) ** r.dd_scaling_gamma, r.min_risk_scale, 1.0))
        # 3.
        risk = I * pct / 100.0 * scale
        # 4. target glide
        tgt = rules.target_equity()
        if r.target_glide and r.mode == "challenge" and tgt is not None and not post_target:
            need = tgt * (1.0 + r.target_cushion_pct / 100.0) - equity
            if need > 0:
                tp_r = intent.tp_distance / sd
                risk = min(risk, 1.25 * need / tp_r)
        # 5. caps
        risk = min(risk, I * r.max_risk_pct / 100.0)
        if firm.max_risk_per_trade_pct is not None:
            risk = min(risk, I * firm.max_risk_per_trade_pct / 100.0 / r.slippage_buffer_mult)
        # 6. open-risk cap
        open_risk = sum(p.risk_amount for p in positions)
        risk = min(risk, I * r.max_open_risk_pct / 100.0 - open_risk)
        if risk <= 0:
            return 0.0, 0.0
        # 7. worst-case budget
        per_risk = r.slippage_buffer_mult + 2.0 * taker * entry / sd
        room = guard.room(rules, equity, positions, prices)
        if room <= 0:
            return 0.0, 0.0
        risk = min(risk, 0.95 * room / per_risk)
        if risk <= 0:
            return 0.0, 0.0
        # 8. qty and leverage cap
        qty = risk / sd
        lev = r.max_leverage if firm.max_leverage is None else min(r.max_leverage, firm.max_leverage)
        open_notional = sum(p.notional(prices.get(p.symbol, p.entry_price) if prices else p.entry_price)
                            for p in positions)
        max_notional = equity * lev - open_notional
        if qty * entry > max_notional:
            qty = max_notional / entry
        if qty <= 0:
            return 0.0, 0.0
        # 9. min notional
        if qty * entry < r.min_notional:
            return 0.0, 0.0
        return float(qty), float(qty * sd)
