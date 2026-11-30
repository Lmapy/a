"""Summaries and on-disk reports for backtests and challenge simulations."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ..utils import get_logger  # noqa: E402

log = get_logger(__name__)

PF_CAP = 99.0  # profit factor reported when there are wins but no losses


def day_keys(index: pd.DatetimeIndex, tz: str = "UTC", reset_hour: int = 0) -> pd.DatetimeIndex:
    """Vectorised firm-day label (tz-naive midnight) of each timestamp; see utils.firm_day_key."""
    local = index.tz_convert(tz) - pd.Timedelta(hours=reset_hour)
    return local.normalize().tz_localize(None)


def _f(x: Any) -> Any:
    """JSON-safe scalar."""
    if isinstance(x, (np.floating, float)):
        x = float(x)
        return x if math.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    return x


def _profit_factor(pnl: np.ndarray) -> float:
    w, l = float(pnl[pnl > 0].sum()), float(-pnl[pnl < 0].sum())
    if l <= 0:
        return PF_CAP if w > 0 else 0.0
    return min(PF_CAP, w / l)


def _daily_series(result) -> pd.Series:
    eq = result.equity
    if eq.empty:
        return pd.Series(dtype=float)
    keys = day_keys(eq.index, result.firm_tz, result.reset_hour)
    return eq["equity"].groupby(keys).last()


def summarize(result) -> dict:
    """Headline statistics of a BacktestResult (all JSON-safe)."""
    eq, init = result.equity, float(result.initial_balance)
    out: dict[str, Any] = {
        "status": result.status.value, "fail_reason": result.fail_reason,
        "start": None if result.start is None else result.start.isoformat(),
        "end": None if result.end is None else result.end.isoformat(),
        "initial_balance": init, "days_traded": int(result.days_traded),
        "passed_at": None if result.passed_at is None else result.passed_at.isoformat(),
    }
    if eq.empty:
        out.update(final_equity=init, total_return_pct=0.0, max_drawdown_pct=0.0, n_trades=0)
        return out
    equity = eq["equity"].to_numpy()
    low = np.minimum(eq["equity_low"].to_numpy(), equity)
    peak = np.maximum.accumulate(np.maximum(np.concatenate([[init], equity[:-1]]), eq["equity_high"].to_numpy()))
    dd = (peak - low) / peak
    daily = _daily_series(result)
    prev = np.concatenate([[init], daily.to_numpy()[:-1]])
    dret = daily.to_numpy() / prev - 1.0
    sharpe = float(dret.mean() / dret.std(ddof=1) * math.sqrt(365)) if len(dret) > 2 and dret.std(ddof=1) > 0 else 0.0
    out.update(
        final_equity=float(equity[-1]), total_return_pct=float((equity[-1] / init - 1) * 100),
        max_drawdown_pct=float(dd.max() * 100),
        worst_day_pct=float(dret.min() * 100) if len(dret) else 0.0,
        best_day_pct=float(dret.max() * 100) if len(dret) else 0.0,
        sharpe_daily=sharpe, n_days=int(len(daily)),
        exposure=float((eq["n_pos"] > 0).mean()),
    )
    td = result.trades_df()
    n = len(td)
    out["n_trades"] = n
    if n:
        pnl = td["pnl"].to_numpy(dtype=float)
        out.update(
            win_rate=float((pnl > 0).mean()), profit_factor=_profit_factor(pnl),
            avg_r=float(td["r_multiple"].mean()), avg_pnl=float(pnl.mean()),
            fees=float(td["fees"].sum()), funding=float(td["funding"].sum()),
            gross_pnl=float(td["gross_pnl"].sum()), net_pnl=float(pnl.sum()),
            exit_reasons={k: int(v) for k, v in td["exit_reason"].value_counts().items()},
        )
        per = {}
        for s, g in td.groupby("symbol"):
            p = g["pnl"].to_numpy(dtype=float)
            per[str(s)] = {"n": int(len(g)), "pnl": float(p.sum()), "win_rate": float((p > 0).mean()),
                           "avg_r": float(g["r_multiple"].mean()), "profit_factor": _profit_factor(p)}
        out["per_symbol"] = per
    else:
        out.update(win_rate=0.0, profit_factor=0.0, avg_r=0.0, fees=0.0, funding=0.0, net_pnl=0.0,
                   exit_reasons={}, per_symbol={})
    # monthly returns (month-end equity vs previous month-end, first vs initial)
    m = eq["equity"].groupby(eq.index.tz_convert("UTC").strftime("%Y-%m")).last()
    mprev = np.concatenate([[init], m.to_numpy()[:-1]])
    out["monthly_returns_pct"] = {str(k): float((v / p0 - 1) * 100) for k, v, p0 in zip(m.index, m.to_numpy(), mprev)}
    return out


# --------------------------------------------------------------------------- writers
def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return _f(o)
    if isinstance(o, (pd.Timestamp,)):
        return o.isoformat()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _dump_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, default=_json_default, allow_nan=False), encoding="utf-8")


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return _f(o)


def _plot_equity(result, path: Path, title: str) -> None:
    eq = result.equity
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    if not eq.empty:
        a1.plot(eq.index, eq["equity"], lw=1.0, label="equity")
        a1.fill_between(eq.index, eq["equity_low"], eq["equity_high"], alpha=0.2, lw=0)
        a1.plot(eq.index, eq["floor_max"], "r--", lw=0.7, label="max floor")
        a1.axhline(result.initial_balance, color="grey", lw=0.5)
        peak = np.maximum.accumulate(eq["equity"].to_numpy())
        a2.fill_between(eq.index, (eq["equity"].to_numpy() / peak - 1) * 100, 0, color="tab:red", alpha=0.5)
    a1.set_title(title)
    a1.legend(loc="upper left", fontsize=8)
    a2.set_ylabel("drawdown %")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def write_backtest_report(result, out_dir, title: str = "Backtest") -> Path:
    """Write summary.json, trades.csv, equity.csv, equity.png and report.md; return ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    s = summarize(result)
    _dump_json(out / "summary.json", _clean(s))
    result.trades_df().to_csv(out / "trades.csv", index=False)
    result.equity.to_csv(out / "equity.csv")
    _plot_equity(result, out / "equity.png", title)
    lines = [f"# {title}", "", f"Status: **{s['status']}**" + (f" ({s['fail_reason']})" if s.get("fail_reason") else ""),
             f"Period: {s.get('start')} -> {s.get('end')}", "", "| metric | value |", "|---|---|"]
    for k in ("total_return_pct", "max_drawdown_pct", "worst_day_pct", "best_day_pct", "sharpe_daily", "n_trades",
              "win_rate", "profit_factor", "avg_r", "fees", "funding", "exposure", "days_traded"):
        if k in s:
            v = s[k]
            lines.append(f"| {k} | {v:.4g} |" if isinstance(v, float) else f"| {k} | {v} |")
    if s.get("per_symbol"):
        lines += ["", "## Per symbol", "", "| symbol | trades | pnl | win rate | avg R | PF |", "|---|---|---|---|---|---|"]
        for sym, d in s["per_symbol"].items():
            lines.append(f"| {sym} | {d['n']} | {d['pnl']:.2f} | {d['win_rate']:.2f} | {d['avg_r']:.3f} | {d['profit_factor']:.2f} |")
    if s.get("monthly_returns_pct"):
        lines += ["", "## Monthly returns (%)", ""]
        lines += [f"- {k}: {v:.2f}" for k, v in s["monthly_returns_pct"].items()]
    lines += ["", "![equity](equity.png)", ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return out


def write_challenge_report(report, mc_table: pd.DataFrame, eval_summary: dict, out_dir,
                           model_trained_until: Optional[str] = None,
                           recommended_risk_pct: Optional[float] = None, title: str = "Challenge simulation") -> Path:
    """Write challenge_summary.json, attempts.csv, mc_risk.csv, challenge.md and challenge.png."""
    from .montecarlo import recommend_risk

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    s = report.summary
    rec = recommended_risk_pct
    if rec is None and mc_table is not None and len(mc_table):
        rec = recommend_risk(mc_table)
    es = eval_summary or {}
    summary = {
        "oos_n_trades": int(es.get("n_trades", 0)),
        "oos_profit_factor": es.get("profit_factor"),
        "oos_avg_r": es.get("avg_r"),
        "oos_total_return_pct": es.get("total_return_pct"),
        "oos_max_drawdown_pct": es.get("max_drawdown_pct"),
        "pass_rate_all": s.get("pass_rate_all"),
        "pass_rate_phase": s.get("pass_rate_phase"),
        "recommended_risk_pct": rec,
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "model_trained_until": model_trained_until,
        "n_attempts": s.get("n_attempts"), "n_censored": s.get("n_censored"),
        "median_days_to_pass": s.get("median_days_to_pass"),
        "fail_reasons": s.get("fail_reasons"), "funded": s.get("funded"),
        "firm": report.firm_name,
    }
    _dump_json(out / "challenge_summary.json", _clean(summary))
    report.attempts_df().to_csv(out / "attempts.csv", index=False)
    if mc_table is not None:
        mc_table.to_csv(out / "mc_risk.csv", index=False)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    if mc_table is not None and len(mc_table):
        a1.plot(mc_table["risk_pct"], mc_table["pass_prob"], "o-", label="pass")
        a1.plot(mc_table["risk_pct"], mc_table["fail_daily"] + mc_table["fail_max"], "s--", label="fail")
        a1.plot(mc_table["risk_pct"], mc_table["timeout"], "^:", label="timeout")
        a1.set_xlabel("risk % per trade")
        a1.set_ylabel("probability")
        a1.legend(fontsize=8)
    a1.set_title("Monte-Carlo risk sweep (phase 1)")
    adf = report.attempts_df()
    if len(adf):
        col = adf["outcome"].map({"passed": "tab:green", "failed": "tab:red", "timeout": "tab:orange"}).fillna("grey")
        a2.scatter(pd.to_datetime(adf["start"]), adf["days"], c=col, s=14)
        a2.set_ylabel("days used")
    a2.set_title("Rolling attempts (green=pass, red=fail)")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out / "challenge.png", dpi=110)
    plt.close(fig)

    lines = [f"# {title}", "", f"Firm preset: {report.firm_name}", "",
             f"- Attempts: {s.get('n_attempts')} (censored {s.get('n_censored')})",
             f"- Pass rate (all phases): {s.get('pass_rate_all')}",
             f"- Pass rate per phase: {s.get('pass_rate_phase')}",
             f"- Median days to pass: {s.get('median_days_to_pass')}",
             f"- Fail reasons: {s.get('fail_reasons')}",
             f"- Funded: {s.get('funded')}",
             f"- OOS trades {summary['oos_n_trades']}, PF {summary['oos_profit_factor']}, avg R {summary['oos_avg_r']}",
             f"- Recommended risk % per trade: {rec}", ""]
    if mc_table is not None and len(mc_table):
        lines += ["## Monte-Carlo risk sweep", "", mc_table.round(4).to_markdown(index=False)
                  if _has_tabulate() else mc_table.round(4).to_string(index=False), ""]
    lines += ["![challenge](challenge.png)", ""]
    (out / "challenge.md").write_text("\n".join(lines), encoding="utf-8")
    return out


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except Exception:
        return False
