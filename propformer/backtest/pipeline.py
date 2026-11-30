"""High-level backtest / challenge entry points used by the CLI."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from ..config import Config, PhaseRules
from ..types import MarketPanel, PredictionSet
from ..utils import atomic_write_json, get_logger
from .challenge import simulate_challenges
from .engine import Backtester, BacktestResult
from .montecarlo import daily_r_sequences, recommend_risk, simulate_risk_grid
from .report import summarize, write_backtest_report, write_challenge_report

log = get_logger(__name__)

# Evaluation phase: no target, loss limits so wide that only strategy + guard behaviour matters.
EVAL_PHASE = PhaseRules(name="eval", profit_target_pct=None, daily_loss_pct=100.0, max_loss_pct=100.0,
                        daily_loss_basis="initial", daily_loss_reference="balance", max_loss_type="static",
                        min_trading_days=0, max_calendar_days=None)


def load_oos_predictions(cfg: Config) -> PredictionSet:
    """Load walk-forward out-of-sample predictions from the artifacts directory."""
    path = cfg.artifacts_path("oos_predictions.npz")
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found - run `propformer train` first")
    return PredictionSet.load(path)


def _prepare(cfg: Config, panel: Optional[MarketPanel], preds: Optional[PredictionSet]):
    if panel is None:
        from ..data.store import load_panel
        panel = load_panel(cfg)
    if preds is None:
        preds = load_oos_predictions(cfg)
    missing = [s for s in preds.symbols if s not in panel.symbols]
    if missing:
        raise ValueError(f"predictions contain symbols absent from the panel: {missing}")
    if list(preds.symbols) != list(panel.symbols):
        panel = panel.select(list(preds.symbols))
    return panel, preds


def run_backtest(cfg: Config, panel: Optional[MarketPanel] = None, preds: Optional[PredictionSet] = None,
                 out_dir=None) -> tuple[BacktestResult, dict]:
    """Continuous evaluation backtest over the OOS range; writes a report; returns (result, summary)."""
    panel, preds = _prepare(cfg, panel, preds)
    bt = Backtester(cfg, panel, preds, phase=EVAL_PHASE, mode="challenge", stop_on_pass=False, stop_on_fail=False)
    rng = bt.pred_range()
    if rng is None:
        raise ValueError("predictions contain no finite values")
    res = bt.run(rng[0], rng[1] + panel.bar_delta, cfg.initial_balance)
    summ = summarize(res)
    out = Path(out_dir) if out_dir is not None else Path(cfg.backtest.report_dir) / "backtest"
    write_backtest_report(res, out, title=f"Evaluation backtest ({cfg.firm.name})")
    log.info("backtest: %d trades, return %.2f%%, maxDD %.2f%%, PF %.2f", summ.get("n_trades", 0),
             summ.get("total_return_pct", 0.0), summ.get("max_drawdown_pct", 0.0), summ.get("profit_factor", 0.0))
    return res, summ


def _trained_until(cfg: Config, preds: PredictionSet) -> Optional[str]:
    meta = cfg.artifacts_path("model", "meta.json")
    try:
        v = json.loads(Path(meta).read_text(encoding="utf-8")).get("trained_until")
        if v:
            return str(v)
    except (OSError, ValueError):
        pass
    v = preds.meta.get("trained_until") if isinstance(preds.meta, dict) else None
    return None if v is None else str(v)


def run_challenge(cfg: Config, panel: Optional[MarketPanel] = None, preds: Optional[PredictionSet] = None,
                  out_dir=None) -> dict:
    """Evaluation backtest + rolling challenges + Monte-Carlo risk sweep; returns challenge_summary dict."""
    panel, preds = _prepare(cfg, panel, preds)
    out = Path(out_dir) if out_dir is not None else Path(cfg.backtest.report_dir)
    res, eval_summary = run_backtest(cfg, panel, preds, out_dir=out / "backtest")
    report = simulate_challenges(cfg, panel, preds)
    daily = daily_r_sequences(res, cfg.firm)
    table = simulate_risk_grid(daily, cfg)
    mc_best = recommend_risk(table) if len(table) else None
    # With no demonstrated edge, the Monte-Carlo optimum drifts to the largest risk tested:
    # extra variance raises the odds of hitting the target by luck before the time cap
    # ("bold play"). Never recommend more than the configured base risk in that case.
    pf = float(eval_summary.get("profit_factor") or 0.0)
    weak_edge = pf < cfg.execution.gate_min_profit_factor or float(eval_summary.get("avg_r") or 0.0) <= 0.0
    rec = mc_best
    if rec is not None and weak_edge and rec > cfg.risk.base_risk_pct:
        log.warning("edge too weak (PF %.2f) to justify the MC optimum of %.2f%% risk; recommending %.2f%%",
                    pf, rec, cfg.risk.base_risk_pct)
        rec = cfg.risk.base_risk_pct
    write_challenge_report(report, table, eval_summary, out, model_trained_until=_trained_until(cfg, preds),
                           recommended_risk_pct=rec)
    report.to_json(out / "challenge_attempts.json")
    summary_path = out / "challenge_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["mc_best_risk_pct"] = mc_best
    summary["edge_too_weak_for_more_risk"] = bool(weak_edge)
    atomic_write_json(summary_path, summary)
    return summary
