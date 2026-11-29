"""Rolling prop-firm challenge simulation on out-of-sample predictions."""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from ..config import Config
from ..types import MarketPanel, PhaseStatus, PredictionSet
from ..utils import get_logger, next_reset
from .engine import Backtester, BacktestResult

log = get_logger(__name__)

DAY = pd.Timedelta(days=1)


@dataclass
class AttemptResult:
    attempt: int
    start: pd.Timestamp
    outcome: str  # passed | failed | timeout | censored
    reason: Optional[str]  # fail reason / failed phase detail
    failed_phase: Optional[str]
    days: float  # calendar days from attempt start to its end
    phases: list[dict] = field(default_factory=list)
    funded: Optional[dict] = None


@dataclass
class ChallengeReport:
    firm_name: str
    attempts: list[AttemptResult]
    summary: dict
    oos_start: Optional[pd.Timestamp] = None
    oos_end: Optional[pd.Timestamp] = None

    def attempts_df(self) -> pd.DataFrame:
        rows = []
        for a in self.attempts:
            row = {"attempt": a.attempt, "start": a.start.isoformat(), "outcome": a.outcome, "reason": a.reason,
                   "failed_phase": a.failed_phase, "days": round(a.days, 3), "phases_passed":
                   sum(1 for p in a.phases if p["outcome"] == "passed")}
            for p in a.phases:
                row[f"{p['phase']}_outcome"] = p["outcome"]
                row[f"{p['phase']}_days"] = p["days"]
                row[f"{p['phase']}_return_pct"] = p["return_pct"]
                row[f"{p['phase']}_trades"] = p["n_trades"]
            if a.funded:
                row["funded_return_pct"] = a.funded["return_pct"]
                row["funded_breach"] = a.funded["breach"]
                row["funded_censored"] = a.funded["censored"]
            rows.append(row)
        return pd.DataFrame(rows)

    def to_dict(self) -> dict:
        return {"firm": self.firm_name, "summary": self.summary,
                "oos_start": None if self.oos_start is None else self.oos_start.isoformat(),
                "oos_end": None if self.oos_end is None else self.oos_end.isoformat(),
                "attempts": [{**a.__dict__, "start": a.start.isoformat()} for a in self.attempts]}

    def to_json(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, default=str), encoding="utf-8")


def _days(a: pd.Timestamp, b: pd.Timestamp) -> float:
    return float((b - a) / DAY)


def simulate_challenges(cfg: Config, panel: MarketPanel, preds: PredictionSet,
                        start_every_days: Optional[int] = None, max_days: Optional[int] = None,
                        include_funded: bool = True) -> ChallengeReport:
    """Run sequential multi-phase challenge attempts starting every ``start_every_days`` days."""
    bcfg, firm = cfg.backtest, cfg.firm
    every = int(start_every_days or bcfg.challenge_start_every_days)
    cap_default = int(max_days or bcfg.challenge_max_days)
    phases = list(firm.phases)
    bts = [Backtester(cfg, panel, preds, phase=ph, mode="challenge", stop_on_pass=True, stop_on_fail=True)
           for ph in phases]
    fbt = Backtester(cfg, panel, preds, phase=firm.funded, mode="funded", stop_on_pass=False, stop_on_fail=True) \
        if include_funded else None
    rng = (bts[0] if bts else fbt).pred_range() if (bts or fbt) else None
    if rng is None:
        return ChallengeReport(firm.name, [], _summarize([], phases), None, None)
    oos_start, oos_end = rng[0], rng[1] + panel.bar_delta  # oos_end exclusive
    init = cfg.initial_balance

    attempts: list[AttemptResult] = []
    s = oos_start
    k = 0
    while s < oos_end:
        t0, cur = s, s
        phase_rows: list[dict] = []
        outcome, reason, failed_phase, end_ts = "passed", None, None, s
        for ph, bt in zip(phases, bts):
            cap = int(ph.max_calendar_days or cap_default)
            end = min(cur + cap * DAY, oos_end)
            if end - cur < panel.bar_delta * 2:
                outcome, end_ts = "censored", oos_end
                break
            res: BacktestResult = bt.run(cur, end, init)
            n_tr = len(res.trades)
            prow = {"phase": ph.name, "outcome": "", "days": 0.0, "return_pct": float(
                (res.equity["equity"].iloc[-1] / init - 1) * 100), "n_trades": n_tr, "days_traded": res.days_traded}
            end_ts = res.end
            if res.status is PhaseStatus.PASSED:
                prow.update(outcome="passed", days=_days(cur, res.passed_at))
                phase_rows.append(prow)
                nxt = next_reset(res.passed_at, firm.timezone, firm.reset_hour)
                cur = max(nxt, res.end)
                end_ts = res.passed_at
                continue
            if res.status is PhaseStatus.FAILED:
                prow.update(outcome="failed", days=_days(cur, res.end))
                outcome, reason, failed_phase = "failed", res.fail_reason, ph.name
            elif end >= oos_end and cur + cap * DAY > oos_end:
                prow.update(outcome="censored", days=_days(cur, res.end))
                outcome, reason, failed_phase = "censored", "data_end", ph.name
            else:
                prow.update(outcome="timeout", days=_days(cur, res.end))
                outcome, reason, failed_phase = "timeout", "time_limit", ph.name
            phase_rows.append(prow)
            break
        funded = None
        if outcome == "passed" and include_funded and fbt is not None:
            fend_req = cur + int(bcfg.funded_eval_days) * DAY
            fend = min(fend_req, oos_end)
            if fend - cur >= panel.bar_delta * 2:
                fres = fbt.run(cur, fend, init)
                funded = {"return_pct": float((fres.equity["equity"].iloc[-1] / init - 1) * 100),
                          "breach": fres.status is PhaseStatus.FAILED, "reason": fres.fail_reason,
                          "censored": bool(fend < fend_req and fres.status is not PhaseStatus.FAILED),
                          "n_trades": len(fres.trades)}
                end_ts = fres.end
            else:
                funded = {"return_pct": 0.0, "breach": False, "reason": None, "censored": True, "n_trades": 0}
        attempts.append(AttemptResult(k, t0, outcome, reason, failed_phase, max(0.0, _days(t0, end_ts)),
                                      phase_rows, funded))
        k += 1
        s = t0 + every * DAY
        if s >= oos_end:
            break
    rep = ChallengeReport(firm.name, attempts, _summarize(attempts, phases), oos_start, oos_end)
    return rep


def _rate(num: int, den: int) -> Optional[float]:
    return None if den == 0 else num / den


def _summarize(attempts: list[AttemptResult], phases) -> dict:
    resolved = [a for a in attempts if a.outcome != "censored"]
    passed = [a for a in resolved if a.outcome == "passed"]
    per_phase: dict[str, Optional[float]] = {}
    for ph in phases:
        reach = [p for a in attempts for p in a.phases if p["phase"] == ph.name and p["outcome"] != "censored"]
        per_phase[ph.name] = _rate(sum(1 for p in reach if p["outcome"] == "passed"), len(reach))
    reasons = Counter(a.reason or a.outcome for a in resolved if a.outcome in ("failed", "timeout"))
    fund = [a.funded for a in passed if a.funded and not a.funded["censored"]]
    return {
        "n_attempts": len(attempts), "n_censored": len(attempts) - len(resolved), "n_resolved": len(resolved),
        "n_passed": len(passed),
        "pass_rate_all": _rate(len(passed), len(resolved)), "pass_rate_phase": per_phase,
        "median_days_to_pass": float(np.median([a.days for a in passed])) if passed else None,
        "fail_reasons": dict(reasons),
        "funded": {
            "n": len(fund), "survival_rate": _rate(sum(1 for f in fund if not f["breach"]), len(fund)),
            "mean_return_pct": float(np.mean([f["return_pct"] for f in fund])) if fund else None,
        },
    }
