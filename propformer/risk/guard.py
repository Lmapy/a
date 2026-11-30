"""Internal risk guard: floors stricter than the firm's, worst-case room, halts."""
from __future__ import annotations

from typing import Iterable, Mapping, Optional

import pandas as pd

from ..config import Config
from ..types import Action, CloseAllAction, HaltAction, PhaseStatus, Position
from ..utils import ensure_utc, next_reset
from .rules import RuleTracker


def _plist(positions) -> list[Position]:
    if positions is None:
        return []
    if isinstance(positions, Mapping):
        return list(positions.values())
    return list(positions)


class RiskGuard:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self._halt_reason: Optional[str] = None
        self._halt_until: Optional[pd.Timestamp] = None
        self._halt_perm = False

    # ------------------------------------------------------------------ floors
    def internal_floors(self, rules: RuleTracker) -> tuple[float, float]:
        r = self.cfg.risk
        ref = rules.day_reference()
        daily = ref - r.daily_loss_buffer * (ref - rules.daily_floor())
        max_ = rules.max_floor() + (1.0 - r.max_loss_buffer) * rules.max_loss_amount()
        return daily, max_

    def effective_floor(self, rules: RuleTracker) -> float:
        return max(self.internal_floors(rules))

    def open_worst_case(self, positions, prices: Mapping[str, float]) -> float:
        r, taker = self.cfg.risk, self.cfg.costs.taker_fee
        tot = 0.0
        for p in _plist(positions):
            mark = prices.get(p.symbol, p.entry_price) if prices else p.entry_price
            if mark is None or mark != mark:
                mark = p.entry_price
            tot += p.worst_case_loss(mark, r.slippage_buffer_mult, taker)
        return tot

    def room(self, rules: RuleTracker, equity: float, positions, prices) -> float:
        return equity - self.effective_floor(rules) - self.open_worst_case(positions, prices)

    # ------------------------------------------------------------------ halts
    def is_halted(self, ts=None) -> bool:
        if self._halt_perm:
            return True
        if self._halt_until is None:
            return False
        return True if ts is None else ensure_utc(ts) < self._halt_until

    @property
    def halt_reason(self) -> Optional[str]:
        return self._halt_reason

    def halt(self, reason: str, until=None) -> None:
        self._halt_reason = reason
        if until is None:
            self._halt_perm, self._halt_until = True, None
        else:
            self._halt_perm, self._halt_until = False, ensure_utc(until)

    def clear_halt(self) -> None:
        self._halt_reason, self._halt_until, self._halt_perm = None, None, False

    # ------------------------------------------------------------------ check
    def _profit_cap_amount(self, rules: RuleTracker) -> Optional[float]:
        caps = []
        r, firm = self.cfg.risk, self.cfg.firm
        if r.daily_profit_cap_pct is not None:
            caps.append(rules.initial_balance * r.daily_profit_cap_pct / 100.0)
        tgt = rules.target_equity()
        if firm.consistency_max_day_share and tgt is not None:
            caps.append(firm.consistency_max_day_share * (tgt - rules.initial_balance) * 0.9)
        return min(caps) if caps else None

    def check(self, ts, equity: float, rules: RuleTracker) -> list[Action]:
        ts = ensure_utc(ts)
        if (not self._halt_perm and self._halt_until is not None and ts >= self._halt_until):
            self.clear_halt()
        firm = self.cfg.firm
        ref = rules.day_reference()
        d_floor, m_floor = self.internal_floors(rules)
        trig: Optional[tuple[str, bool]] = None  # (reason, permanent)
        if rules.status is PhaseStatus.FAILED:
            trig = ("rules_failed", True)
        elif equity <= m_floor:
            trig = ("guard_max", True)
        elif equity <= d_floor:
            trig = ("guard_daily", False)
        else:
            soft = self.cfg.risk.soft_daily_stop_pct
            if soft is not None and equity <= ref * (1.0 - soft / 100.0):
                trig = ("guard_soft_daily", False)
            else:
                cap = self._profit_cap_amount(rules)
                if cap is not None and equity - ref >= cap:
                    trig = ("guard_profit_cap", False)
        if trig is None or self._halt_perm:
            return []
        reason, perm = trig
        if self._halt_reason == reason and self.is_halted(ts):
            return []
        until = None if perm else next_reset(ts, firm.timezone, firm.reset_hour)
        self.halt(reason, until)
        return [CloseAllAction(reason), HaltAction(reason, until)]

    # ------------------------------------------------------------------ persistence
    def state_dict(self) -> dict:
        return {
            "halt_reason": self._halt_reason, "halt_perm": self._halt_perm,
            "halt_until": None if self._halt_until is None else self._halt_until.isoformat(),
        }

    def load_state_dict(self, d: dict) -> None:
        self._halt_reason = d.get("halt_reason")
        self._halt_perm = bool(d.get("halt_perm", False))
        u = d.get("halt_until")
        self._halt_until = ensure_utc(u) if u else None
