"""End-to-end on synthetic data in a temp dir: data -> walk-forward -> final -> backtest -> challenge -> live step."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from propformer.backtest.pipeline import run_backtest, run_challenge
from propformer.cli import DEMO_OVERRIDES
from propformer.config import Config
from propformer.data import download, load_panel
from propformer.execution.live import LiveTrader
from propformer.execution.notify import Notifier
from propformer.execution.paper_broker import PaperBroker
from propformer.execution.state import StateStore, TradeLog
from propformer.model.predictor import Predictor
from propformer.model.train import prepare_arrays, run_walk_forward, train_final


@pytest.mark.slow
def test_full_pipeline_and_live_step(tmp_path):
    ov = dict(DEMO_OVERRIDES)
    ov.update({"data.synthetic_bars": 4000, "data.symbols": ["BTCUSDT", "ETHUSDT"],
               "train.max_epochs": 2, "backtest.mc_runs": 100})
    ov.update({"train.artifacts_dir": str(tmp_path / "art"), "backtest.report_dir": str(tmp_path / "art" / "reports"),
               "data.data_dir": str(tmp_path / "data"), "execution.state_dir": str(tmp_path / "state")})
    cfg = Config.load(None, overrides=[f"{k}={json.dumps(v)}" for k, v in ov.items()])

    download(cfg)  # synthetic: a no-op, must not raise or touch the network
    panel = load_panel(cfg)
    arrays = prepare_arrays(cfg, panel)
    run_walk_forward(cfg, panel, arrays)
    assert cfg.artifacts_path("oos_predictions.npz").exists() and cfg.artifacts_path("wf_report.json").exists()
    model_dir = train_final(cfg, panel, arrays)
    assert (model_dir / "meta.json").exists()

    _, bt = run_backtest(cfg)
    rd = tmp_path / "art" / "reports"
    assert (rd / "backtest" / "summary.json").exists() and "n_trades" in bt
    summary = run_challenge(cfg)
    for f in ("challenge_summary.json", "attempts.csv", "mc_risk.csv", "challenge.md", "challenge.png"):
        assert (rd / f).exists(), f
    d = json.loads((rd / "challenge_summary.json").read_text(encoding="utf-8"))
    for k in ("oos_n_trades", "oos_profit_factor", "oos_avg_r", "pass_rate_all", "pass_rate_phase",
              "recommended_risk_pct", "generated_at", "model_trained_until"):
        assert k in d and k in summary

    # inference + one live step on the last bars with a paper broker and a fake price function
    pred = Predictor.load(model_dir)
    sub = panel.tail(max(pred.required_history, 300))
    out = pred.predict_last(sub)
    assert out and set(out) <= set(pred.symbols)
    now = sub.index[-1] + sub.bar_delta + pd.Timedelta(seconds=cfg.execution.bar_delay_sec + 5)
    last_close = {s: float(sub.close[-1, i]) for i, s in enumerate(sub.symbols)}
    broker = PaperBroker(cfg.costs, 100_000.0, lambda syms: {s: last_close[s] for s in syms},
                         tmp_path / "broker.json", clock=lambda: now)
    trader = LiveTrader(cfg, broker, pred, lambda: sub, Notifier(cfg.execution), StateStore(tmp_path / "s.json"),
                        TradeLog(tmp_path / "t.csv"), clock=lambda: now, initial_balance=100_000.0)
    trader.step(now)
    assert trader.last_bar == sub.index[-1] + sub.bar_delta  # decision time = close of the last bar
    assert (tmp_path / "s.json").exists()
