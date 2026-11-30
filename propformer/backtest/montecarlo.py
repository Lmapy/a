"""Monte-Carlo risk sweep: block-bootstrap firm-days of realised R multiples."""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from ..config import Config, FirmRules
from ..utils import get_logger
from .report import day_keys

log = get_logger(__name__)

MAX_TRADES_PER_DAY = 12  # extra trades in a single bootstrapped day are ignored


def daily_r_sequences(result, firm: Optional[FirmRules] = None) -> list[list[float]]:
    """R multiples of closed trades grouped by firm-day (days without trades give ``[]``)."""
    tz = firm.timezone if firm is not None else result.firm_tz
    rh = firm.reset_hour if firm is not None else result.reset_hour
    eq_idx = result.equity.index
    if len(eq_idx) == 0:
        return []
    days = pd.date_range(day_keys(eq_idx[:1], tz, rh)[0], day_keys(eq_idx[-1:], tz, rh)[0], freq="D")
    out: dict[pd.Timestamp, list[float]] = {d: [] for d in days}
    td = sorted(result.trades, key=lambda t: t.closed_at)
    if td:
        keys = day_keys(pd.DatetimeIndex([t.closed_at for t in td]), tz, rh)
        for t, k in zip(td, keys):
            out.setdefault(k, []).append(float(t.r_multiple))
    return [out[k] for k in sorted(out)]


def _pad(daily_r: list[list[float]]) -> np.ndarray:
    k = max(1, min(MAX_TRADES_PER_DAY, max((len(d) for d in daily_r), default=1)))
    m = np.full((len(daily_r), k), np.nan)
    for i, d in enumerate(daily_r):
        d = d[:k]
        m[i, :len(d)] = d
    return m


def simulate_risk_grid(daily_r: list[list[float]], cfg: Config, risk_grid: Optional[list[float]] = None,
                       n_runs: Optional[int] = None, seed: Optional[int] = None) -> pd.DataFrame:
    """Pass/fail probabilities of phase 1 per per-trade risk %.

    Sizing mirrors the live sizer: risk = initial * pct * dd_scale, capped by ``max_risk_pct`` and
    the target glide; the firm's daily / max floors are applied after every trade, the internal
    soft-daily / buffered daily floor stops trading for the rest of the firm-day and the buffered
    max floor stops the run (counted as timeout).
    """
    bc, rk = cfg.backtest, cfg.risk
    grid = [float(x) for x in (risk_grid if risk_grid is not None else bc.mc_risk_grid)]
    N = int(n_runs or bc.mc_runs)
    rng_seed = bc.mc_seed if seed is None else seed
    ph = cfg.firm.phases[0] if cfg.firm.phases else cfg.firm.funded
    I = cfg.initial_balance
    max_days = int(ph.max_calendar_days or bc.challenge_max_days)
    cols = ["risk_pct", "pass_prob", "fail_daily", "fail_max", "timeout", "median_days"]
    S = len(daily_r)
    if S == 0:
        return pd.DataFrame([[r, 0.0, 0.0, 0.0, 1.0, np.nan] for r in grid], columns=cols)
    R = _pad(daily_r)
    K = R.shape[1]
    block = max(1, int(bc.mc_block_days))
    rng = np.random.default_rng(rng_seed)
    nb = -(-max_days // block)
    starts = rng.integers(0, S, size=(N, nb))
    day_idx = ((starts[:, :, None] + np.arange(block)[None, None, :]) % S).reshape(N, -1)[:, :max_days]

    amt = I * ph.max_loss_pct / 100.0
    trailing = ph.max_loss_type != "static"
    tgt = None if ph.profit_target_pct is None else I * (1 + ph.profit_target_pct / 100.0)
    tp_r = cfg.labels.tp_r
    cap_amt = I * rk.max_risk_pct / 100.0
    if cfg.firm.max_risk_per_trade_pct is not None:
        cap_amt = min(cap_amt, I * cfg.firm.max_risk_per_trade_pct / 100.0 / rk.slippage_buffer_mult)
    full = rk.max_loss_buffer * amt

    rows = []
    for pct in grid:
        eq = np.full(N, I)
        hwm = np.full(N, I)
        active = np.ones(N, bool)
        code = np.zeros(N, np.int8)  # 0 timeout, 1 pass, 2 fail daily, 3 fail max
        end_day = np.full(N, max_days, np.int64)
        tdays = np.zeros(N, np.int64)
        for d in range(max_days):
            src = day_idx[:, d]
            ref = eq.copy()
            day_floor = ref - ph.daily_loss_pct / 100.0 * (I if ph.daily_loss_basis == "initial" else ref)
            internal_daily = ref - rk.daily_loss_buffer * (ref - day_floor)
            soft = ref * (1 - rk.soft_daily_stop_pct / 100.0) if rk.soft_daily_stop_pct is not None else None
            halted = np.zeros(N, bool)
            traded = np.zeros(N, bool)
            for k in range(K):
                r = R[src, k]
                go = active & ~halted & np.isfinite(r)
                if not go.any():
                    continue
                maxfl = np.minimum(hwm - amt, I) if (trailing and ph.trailing_lock_at_initial) else (
                    hwm - amt if trailing else np.full(N, I - amt))
                int_max = maxfl + (1 - rk.max_loss_buffer) * amt
                dead = go & (eq <= int_max)
                if dead.any():
                    active &= ~dead
                    end_day[dead] = d
                    go &= ~dead
                headroom = eq - int_max
                scale = np.clip(np.power(np.clip(headroom / full, 0.0, None), rk.dd_scaling_gamma),
                                rk.min_risk_scale, 1.0)
                risk = np.minimum(I * pct / 100.0 * scale, cap_amt)
                if tgt is not None and rk.target_glide:
                    need = tgt * (1 + rk.target_cushion_pct / 100.0) - eq
                    risk = np.where(need > 0, np.minimum(risk, 1.25 * need / tp_r), risk)
                eq = np.where(go, eq + np.nan_to_num(r) * risk, eq)
                hwm = np.maximum(hwm, eq)
                traded |= go
                low_d = go & (eq <= day_floor)
                low_m = go & (eq <= maxfl)
                fm = low_m
                fd = low_d & ~low_m
                for mask, c in ((fm, 3), (fd, 2)):
                    if mask.any():
                        code[mask] = c
                        active &= ~mask
                        end_day[mask] = d
                halted |= go & ((eq <= internal_daily) | ((eq <= soft) if soft is not None else False))
                if tgt is not None:
                    ok = go & active & (eq >= tgt) & ((tdays + traded) >= ph.min_trading_days)
                    if ok.any():
                        code[ok] = 1
                        active &= ~ok
                        end_day[ok] = d
            tdays += traded
            if not active.any():
                break
        passed = code == 1
        rows.append([pct, float(passed.mean()), float((code == 2).mean()), float((code == 3).mean()),
                     float((code == 0).mean()),
                     float(np.median(end_day[passed] + 1)) if passed.any() else float("nan")])
    return pd.DataFrame(rows, columns=cols)


def recommend_risk(table: pd.DataFrame) -> float:
    """Risk % with the highest pass probability; ties go to the lower risk."""
    if table is None or len(table) == 0:
        return 0.0
    best = table["pass_prob"].max()
    cand = table[table["pass_prob"] >= best - 1e-12]
    return float(cand["risk_pct"].min())
