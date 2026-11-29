"""Decision engine shared by backtest, challenge simulation, paper and live trading."""
from __future__ import annotations

from typing import Mapping, Optional

import pandas as pd

from ..config import Config
from ..risk.guard import RiskGuard
from ..types import (Action, CloseAction, CloseAllAction, HaltAction, OpenAction, PhaseStatus,
                     Position, Side, SymbolBar, SymbolPrediction, Trade)
from ..utils import ensure_utc, firm_day_key, floor_to_bar, get_logger, timeframe_to_timedelta
from .signals import generate_intents, side_intent
from .sizing import PropRiskSizer

log = get_logger(__name__)

# Weekend window (UTC) when firm.weekend_holding_allowed is False.
WEEKEND_START = (4, 20)  # Friday 20:00
WEEKEND_END = (6, 22)  # Sunday 22:00


def in_weekend_window(ts: pd.Timestamp) -> bool:
    wd, h = ts.weekday(), ts.hour
    return (wd == WEEKEND_START[0] and h >= WEEKEND_START[1]) or wd == 5 or \
        (wd == WEEKEND_END[0] and h < WEEKEND_END[1])


class DecisionEngine:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.guard = RiskGuard(cfg)
        self.sizer = PropRiskSizer(cfg)
        self.bar_delta = timeframe_to_timedelta(cfg.data.timeframe)
        self.cooldown_until: dict[str, pd.Timestamp] = {}
        self.micro_days: set[str] = set()
        self._final_halt = False

    # ------------------------------------------------------------------ main
    def on_bar(self, ts, bars: dict[str, SymbolBar], preds: dict[str, SymbolPrediction],
               balance: float, equity: float, positions, rules) -> list[Action]:
        cfg, risk, firm = self.cfg, self.cfg.risk, self.cfg.firm
        ts = ensure_utc(ts)
        positions = list(positions.values()) if isinstance(positions, Mapping) else list(positions or [])
        # 1. terminal status
        if rules.status in (PhaseStatus.PASSED, PhaseStatus.FAILED):
            if self._final_halt:
                return []
            self._final_halt = True
            reason = "passed" if rules.status is PhaseStatus.PASSED else f"failed:{rules.fail_reason}"
            self.guard.halt(reason, None)
            return [CloseAllAction(reason), HaltAction(reason, None)]
        # 2. guard triggers
        acts = self.guard.check(ts, equity, rules)
        if acts:
            return acts
        # 3. halted
        if self.guard.is_halted(ts):
            return [CloseAllAction("halted")] if positions else []
        # 4. weekend rule
        if not firm.weekend_holding_allowed and in_weekend_window(ts):
            return [CloseAllAction("weekend")] if positions else []
        # 5. target
        tgt = rules.target_equity()
        post_target = False
        if risk.mode == "challenge" and tgt is not None:
            if equity >= tgt * (1.0 + risk.target_cushion_pct / 100.0) and positions:
                return [CloseAllAction("target")]
            post_target = balance >= tgt
            no_entries = post_target and risk.post_target_mode == "stop"
        else:
            no_entries = False
        # 6. exits
        closes: list[CloseAction] = []
        closing: set[str] = set()
        for p in positions:
            reason = None
            if p.bars_held >= cfg.labels.horizon_bars:
                reason = "time"
            elif cfg.strategy.exit_on_flip and p.symbol in bars and p.symbol in preds:
                opp = side_intent(ts, p.symbol, p.side.opposite, bars[p.symbol], preds[p.symbol], cfg)
                if opp is not None and opp.ev_r >= cfg.strategy.flip_ev_r:
                    reason = "flip"
            if reason:
                closes.append(CloseAction(p.symbol, reason))
                closing.add(p.symbol)
        # 7. entries
        opens: list[OpenAction] = []
        if not no_entries:
            opens = self._entries(ts, bars, preds, equity, positions, closing, rules, post_target)
        return [*closes, *opens]

    def _entries(self, ts, bars, preds, equity, positions, closing, rules, post_target):
        cfg, risk, firm = self.cfg, self.cfg.risk, self.cfg.firm
        day = firm_day_key(ts, firm.timezone, firm.reset_hour)
        if post_target and day in self.micro_days:
            return []
        intents = generate_intents(ts, bars, preds, cfg, relaxed=post_target)
        if post_target:
            # Post-target micro trades exist only to accumulate the firm's minimum
            # trading days at ~0.05% risk, so take the best setup even if its EV is
            # slightly negative rather than stall the pass.
            intents = intents[:1]
        max_pos = risk.max_positions
        if firm.max_open_positions is not None:
            max_pos = min(max_pos, firm.max_open_positions)
        max_new = 1 if post_target else cfg.strategy.max_new_trades_per_bar
        prices = {s: b.close for s, b in bars.items()}
        virtual = list(positions)  # includes closing ones for risk/budget (conservative)
        counted = [p for p in positions if p.symbol not in closing]
        held = {p.symbol for p in positions}
        opens: list[OpenAction] = []
        for it in intents:
            if len(opens) >= max_new or len(counted) >= max_pos:
                break
            if it.symbol in held or it.symbol in closing:
                continue
            cd = self.cooldown_until.get(it.symbol)
            if cd is not None and ts <= cd:
                continue
            if sum(1 for p in counted if p.side is it.side) >= risk.max_same_direction:
                continue
            qty, ramt = self.sizer.size(it, equity, rules, self.guard, virtual, prices, post_target)
            if qty <= 0:
                continue
            sign = it.side.sign
            tag = "micro" if post_target else "normal"
            stop_price = it.entry_price - sign * it.stop_distance
            tp_price = it.entry_price + sign * it.tp_distance
            opens.append(OpenAction(it.symbol, it.side, qty, it.stop_distance, it.tp_distance,
                                    stop_price, tp_price, ramt, it, tag))
            vp = Position(it.symbol, it.side, qty, it.entry_price, stop_price, tp_price, ts, ramt, tag=tag)
            virtual.append(vp)
            counted.append(vp)
            held.add(it.symbol)
            if post_target:
                self.micro_days.add(day)
        return opens

    # ------------------------------------------------------------------ callbacks
    def on_position_opened(self, pos: Position, ts=None) -> None:
        if pos.tag == "micro":
            f = self.cfg.firm
            self.micro_days.add(firm_day_key(ts if ts is not None else pos.opened_at, f.timezone, f.reset_hour))

    def on_trade_closed(self, trade: Trade) -> None:
        if trade.exit_reason == "sl" and self.cfg.strategy.cooldown_bars > 0:
            end = floor_to_bar(trade.closed_at, self.cfg.data.timeframe) \
                + self.cfg.strategy.cooldown_bars * self.bar_delta
            prev = self.cooldown_until.get(trade.symbol)
            self.cooldown_until[trade.symbol] = end if prev is None else max(prev, end)

    # ------------------------------------------------------------------ persistence
    def state_dict(self) -> dict:
        return {
            "cooldown_until": {s: t.isoformat() for s, t in self.cooldown_until.items()},
            "micro_days": sorted(self.micro_days),
            "final_halt": self._final_halt,
            "guard": self.guard.state_dict(),
        }

    def load_state_dict(self, d: dict) -> None:
        self.cooldown_until = {s: ensure_utc(t) for s, t in d.get("cooldown_until", {}).items()}
        self.micro_days = set(d.get("micro_days", []))
        self._final_halt = bool(d.get("final_halt", False))
        self.guard.load_state_dict(d.get("guard", {}))
