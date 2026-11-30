"""PropFormer command line interface (DESIGN 5.10)."""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable, Optional

from .config import Config
from .utils import setup_logging

DEFAULT_CONFIG = "configs/default.yaml"

EPILOG = """\
typical workflow:
  propformer init-config -o my.yaml       write a fully expanded config to edit
  propformer download                     fetch history (data.source)
  propformer train                        walk-forward (honest OOS predictions) + final model
  propformer backtest                     continuous OOS backtest
  propformer challenge                    rolling challenge attempts + Monte-Carlo risk sweep
  propformer paper                        paper-trade on live prices (no orders sent)
  propformer live --i-accept-the-risk     real orders (go-live gate must pass, or --force)

several prop accounts: run ONE PROCESS PER ACCOUNT. Either give each its own config file
  propformer --config acct_a.yaml live --i-accept-the-risk
  propformer --config acct_b.yaml live --i-accept-the-risk
or override the per-account settings on the command line:
  propformer --set execution.account_name=acct_b --set execution.api_key_env=B_KEY \\
             --set execution.api_secret_env=B_SECRET live --i-accept-the-risk
State (positions, rule tracker, trade log) is kept per account_name in execution.state_dir.
API keys are read from the environment variables named in the config (or a .env file); use
trade-only keys with withdrawals disabled.  No software can guarantee passing a challenge.
"""


class CliError(Exception):
    """A user-facing error: printed without traceback, exit code 2."""


# --------------------------------------------------------------------------- config / helpers
def load_config(args) -> Config:
    explicit = args.config is not None
    path = args.config or DEFAULT_CONFIG
    if not Path(path).exists():
        if explicit:
            raise CliError(f"config file not found: {path}")
        print(f"note: {path} not found, using built-in defaults", file=sys.stderr)
        path = None
    try:
        return Config.load(path, firm=args.firm, overrides=args.set)
    except FileNotFoundError as e:
        raise CliError(f"file not found: {e.filename}") from e
    except Exception as e:  # noqa: BLE001  (pydantic ValidationError, bad override, yaml error)
        raise CliError(f"invalid configuration: {e}") from e


def check_gate(cfg: Config) -> tuple[bool, list[str], dict]:
    """Go-live gate: challenge_summary.json must meet the configured thresholds."""
    x = cfg.execution
    path = Path(cfg.backtest.report_dir) / "challenge_summary.json"
    if not path.exists():
        return False, [f"{path} not found - run `propformer train` and `propformer challenge` first"], {}
    try:
        s = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return False, [f"{path} is not valid JSON"], {}
    reasons: list[str] = []
    checks = (
        ("oos_n_trades", x.gate_min_trades, "out-of-sample trades"),
        ("oos_profit_factor", x.gate_min_profit_factor, "out-of-sample profit factor"),
        ("pass_rate_all", x.gate_min_pass_rate, "challenge pass rate"),
    )
    for key, need, label in checks:
        v = s.get(key)
        if v is None or not isinstance(v, (int, float)) or v != v or v < need:
            reasons.append(f"{label} {v!r} < required {need} ({key})")
    return not reasons, reasons, s


def _fmt_money(x) -> str:
    try:
        return f"{float(x):,.2f}"
    except (TypeError, ValueError):
        return str(x)


def _print_kv(d: dict, keys: Optional[list[str]] = None) -> None:
    for k in keys or list(d):
        if k in d and not isinstance(d[k], (dict, list)):
            v = d[k]
            print(f"  {k:<26} {v:.4g}" if isinstance(v, float) else f"  {k:<26} {v}")


# --------------------------------------------------------------------------- commands
def cmd_init_config(args, cfg: Config) -> int:
    out = Path(args.output)
    if out.exists() and not args.overwrite:
        raise CliError(f"{out} exists (use --overwrite to replace it)")
    out.parent.mkdir(parents=True, exist_ok=True)
    cfg.dump(out)
    print(f"wrote {out}  (fully expanded; edit the firm rules to match YOUR firm)")
    print(f"use it with:  propformer --config {out} <command>")
    return 0


def cmd_download(args, cfg: Config) -> int:
    from .data import download

    if cfg.data.source == "synthetic":
        print("data.source is 'synthetic': nothing to download")
        return 0
    print(f"downloading {len(cfg.data.symbols)} symbols {cfg.data.timeframe} from {cfg.data.source} "
          f"into {cfg.data.data_dir}/ ...")
    download(cfg)
    print("done")
    return 0


def cmd_train(args, cfg: Config) -> int:
    from .data.store import load_panel
    from .model.train import prepare_all, run_walk_forward, train_final

    t0 = time.time()
    panel = load_panel(cfg)
    print(f"panel: {panel.T} bars x {panel.A} symbols ({panel.index[0]:%Y-%m-%d} .. {panel.index[-1]:%Y-%m-%d})")
    arrays = prepare_all(cfg, panel)
    if len(arrays) >= 5 and arrays[4] is not None:
        print(f"market map: {arrays[4].shape[2]} bins x {arrays[4].shape[3]} channels per asset")
    if len(arrays) == 6:
        print(f"forecast head: {arrays[5]['occ'].shape[2] - 2} bins, horizon {cfg.labels.horizon_bars} bars, "
              f"{int(arrays[5]['ok'].sum())} valid (bar, asset) targets")
    if not args.final_only:
        print("walk-forward training (out-of-sample predictions) ...")
        run_walk_forward(cfg, panel, arrays)
        print(f"  wrote {cfg.artifacts_path('oos_predictions.npz')} and wf_report.json")
    if not args.wf_only:
        print("training final model ...")
        out = train_final(cfg, panel, arrays)
        print(f"  wrote {out}")
    print(f"training finished in {time.time() - t0:.0f}s")
    return 0


def cmd_explain_map(args, cfg: Config) -> int:
    from .data.store import load_fine_panel, load_panel
    from .model.explain import explain_map
    from .model.predictor import Predictor

    model_dir = cfg.artifacts_path("model")
    if not (model_dir / "meta.json").exists():
        raise CliError(f"no trained model in {model_dir} - run `propformer train` first")
    pred = Predictor.load(model_dir)
    if not (pred.uses_map or pred.uses_forecast):
        raise CliError("this model neither reads the market map nor has the forecast head "
                       "(train with --set market_map.enabled=true and/or market_map.forecast=true)")
    fine = load_fine_panel(cfg)
    if fine is None:
        print("WARNING: no fine-timeframe data; the map falls back to main-timeframe bars", file=sys.stderr)
    try:
        explain_map(cfg, pred, load_panel(cfg), fine, args.symbol, args.time, args.out)
    except ValueError as e:
        raise CliError(str(e)) from e
    return 0


def cmd_backtest(args, cfg: Config) -> int:
    from propformer.backtest.pipeline import run_backtest

    res, summary = run_backtest(cfg)
    print("backtest summary:")
    _print_kv(summary, ["total_return_pct", "max_drawdown_pct", "worst_day_pct", "best_day_pct", "sharpe",
                        "n_trades", "win_rate", "profit_factor", "avg_r", "fees"])
    print(f"reports in {cfg.backtest.report_dir}")
    return 0


def cmd_challenge(args, cfg: Config) -> int:
    from propformer.backtest.pipeline import run_challenge

    summary = run_challenge(cfg)
    print("challenge summary:")
    _print_kv(summary, ["oos_n_trades", "oos_profit_factor", "oos_avg_r", "pass_rate_all",
                        "recommended_risk_pct", "model_trained_until"])
    ok, reasons, _ = check_gate(cfg)
    print("go-live gate: " + ("PASSED" if ok else "NOT passed - " + "; ".join(reasons)))
    print(f"reports in {cfg.backtest.report_dir}")
    return 0


def _build_trader(cfg: Config, mode: str, signals_only: bool = False):
    """Assemble predictor + broker + feed + LiveTrader for paper / signals / live."""
    from .data.ccxt_source import fetch_recent_panel, make_exchange
    from .execution.live import LiveTrader, state_paths
    from .execution.notify import Notifier
    from .execution.paper_broker import PaperBroker, ccxt_price_fn
    from .execution.state import StateStore, TradeLog
    from .model.predictor import Predictor

    xc = cfg.execution
    model_dir = cfg.artifacts_path("model")
    if not (model_dir / "meta.json").exists():
        raise CliError(f"no trained model in {model_dir} - run `propformer train` first")
    predictor = Predictor.load(model_dir)
    state_p, trades_p, broker_p = state_paths(cfg, mode)
    n_hist = max(xc.history_bars, predictor.required_history)
    initial: Optional[float] = None
    if mode == "live":
        from .execution.ccxt_broker import CcxtBroker

        try:
            broker = CcxtBroker(cfg)
        except RuntimeError as e:
            raise CliError(str(e)) from e
        data_ex = broker.ex
    else:
        data_ex = make_exchange(xc.exchange)  # public market data only, no keys
        initial = float(xc.paper_initial_balance or cfg.firm.account_size)
        broker = PaperBroker(cfg.costs, initial, ccxt_price_fn(data_ex), state_path=broker_p)

    def feed():
        return fetch_recent_panel(data_ex, predictor.symbols, cfg.data.timeframe, n_hist)

    fine_feed = None
    if predictor.uses_map:
        from .utils import timeframe_to_seconds

        mc = predictor.map_cfg
        n_fine = int(7 * 86400 / timeframe_to_seconds(mc.fine_timeframe)) + 48

        def fine_feed():
            return fetch_recent_panel(data_ex, predictor.symbols, mc.fine_timeframe, n_fine)

    trader = LiveTrader(cfg, broker, predictor, feed, Notifier(xc, background=True), StateStore(state_p),
                        TradeLog(trades_p), signals_only=signals_only, initial_balance=initial, mode=mode,
                        fine_feed=fine_feed)
    return trader


def _run_trader(cfg: Config, mode: str, signals_only: bool = False) -> int:
    from dotenv import find_dotenv, load_dotenv

    from .execution.live import ConfigMismatchError

    load_dotenv(find_dotenv(usecwd=True))  # API keys / Telegram settings from a .env file
    setup_logging("INFO", Path(cfg.execution.log_dir) / f"{cfg.execution.account_name}_{mode}.log")
    try:
        trader = _build_trader(cfg, mode, signals_only)
    except ConfigMismatchError as e:
        raise CliError(str(e)) from e
    if trader.stopped:
        raise CliError(f"this account's state says trading stopped ({trader.stopped}). Inspect with "
                       f"`propformer status`; run `propformer status --reset-account` to start a new attempt.")
    print(f"running {mode}{' (signals-only)' if signals_only else ''} for account "
          f"'{cfg.execution.account_name}' - Ctrl+C to stop")
    trader.run_forever()
    return 0


def cmd_paper(args, cfg: Config) -> int:
    return _run_trader(cfg, "signals" if args.signals_only else "paper", args.signals_only)


def cmd_live(args, cfg: Config) -> int:
    if not args.i_accept_the_risk:
        raise CliError("live trading sends REAL orders and can lose money, including a challenge fee. "
                       "Re-run with --i-accept-the-risk to confirm you understand this.")
    ok, reasons, _ = check_gate(cfg)
    if not ok:
        msg = "go-live gate NOT passed:\n  - " + "\n  - ".join(reasons)
        if not args.force:
            raise CliError(msg + "\nFix the model/strategy (or paper trade longer); --force overrides the gate "
                                 "at your own risk.")
        print("WARNING: " + msg + "\n  --force given: continuing anyway.", file=sys.stderr)
    return _run_trader(cfg, "live")


def _mode_states(cfg: Config):
    from .execution.live import state_paths

    for mode in ("live", "paper", "signals"):
        sp, tp, bp = state_paths(cfg, mode)
        if sp.exists():
            yield mode, sp, tp, bp


def _rule_view(cfg: Config, st: dict) -> Optional[dict]:
    """Firm floors, internal (stricter) floors and worst-case room from a persisted state."""
    from .risk.guard import RiskGuard
    from .risk.rules import RuleTracker
    from .types import Position

    if not st.get("rules"):
        return None
    try:
        rules = RuleTracker.from_dict(cfg.firm, cfg.phase_rules(), st["rules"])
    except Exception:  # noqa: BLE001  (state written under a different firm/phase config)
        return None
    guard = RiskGuard(cfg)
    book = [Position.from_dict(d) for d in st.get("book", {}).values()]
    equity = float((st.get("last") or {}).get("equity") or rules.initial_balance)
    d_int, m_int = guard.internal_floors(rules)
    return {"daily_floor": rules.daily_floor(), "max_floor": rules.max_floor(), "floor": rules.floor(),
            "internal_daily": d_int, "internal_max": m_int, "target": rules.target_equity(),
            "room": guard.room(rules, equity, book, {}), "days": rules.days_traded}


def _confirm(prompt: str) -> bool:
    try:
        return input(prompt).strip().lower() in ("y", "yes")
    except EOFError:
        return False


def _status_clear_halt(cfg: Config, yes: bool) -> int:
    from .execution.state import StateStore

    states = list(_mode_states(cfg))
    if not states:
        print("no state found - nothing to clear")
    for mode, sp, _tp, _bp in states:
        store = StateStore(sp)
        st = store.load()
        g = st.get("engine", {}).get("guard", {})
        if not g.get("halt_reason"):
            print(f"[{mode}] no guard halt is set")
            continue
        print(f"[{mode}] guard halt: {g['halt_reason']}"
              + ("  (permanent)" if g.get("halt_perm") else f"  (until {g.get('halt_until')})"))
        if not yes and not _confirm("Clear this halt and allow trading to resume? The halt protects the "
                                    "account's rule limits. Type 'yes' to confirm: "):
            print("not cleared")
            continue
        g.update(halt_reason=None, halt_perm=False, halt_until=None)
        store.save(st)
        print(f"[{mode}] halt cleared (stop the running process first, if any, then restart it)")
    return 0


def _status_reset_account(cfg: Config, yes: bool) -> int:
    found = list(_mode_states(cfg))
    if not found:
        print("no state found - nothing to reset")
        return 0
    if not yes and not _confirm(f"Archive all state files of account '{cfg.execution.account_name}' so it "
                                f"starts fresh (new phase/account)? Type 'yes' to confirm: "):
        print("not reset")
        return 0
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for _mode, sp, tp, bp in found:
        for f in (sp, tp, bp):
            if f.exists():
                dest = f.with_name(f"{f.stem}.{stamp}{f.suffix}.bak")
                f.replace(dest)
                print(f"archived {f} -> {dest}")
    print("account state reset; the next `paper`/`live` run starts a fresh attempt")
    return 0


def cmd_status(args, cfg: Config) -> int:
    from .execution.state import StateStore, TradeLog

    if args.clear_halt and args.reset_account:
        raise CliError("use only one of --clear-halt / --reset-account")
    if args.clear_halt:
        return _status_clear_halt(cfg, args.yes)
    if args.reset_account:
        return _status_reset_account(cfg, args.yes)

    x = cfg.execution
    print(f"account '{x.account_name}' | state dir {x.state_dir} | firm {cfg.firm.name}")
    found = False
    for mode, sp, tp, _bp in _mode_states(cfg):
        found = True
        st = StateStore(sp).load()
        r, last = st.get("rules", {}), st.get("last", {})
        print(f"\n[{mode}] phase status: {r.get('status', '?')}"
              + (f" ({r.get('fail_reason')})" if r.get("fail_reason") else "")
              + (f" | STOPPED: {st['stopped']}" if st.get("stopped") else ""))
        print(f"  initial {_fmt_money(r.get('initial'))} | balance {_fmt_money(last.get('balance'))} | "
              f"equity {_fmt_money(last.get('equity'))} | updated {last.get('ts', '-')}")
        print(f"  trading days {len(r.get('trading_days', []))} | high-water {_fmt_money(r.get('hwm'))} | "
              f"day start balance {_fmt_money(r.get('day_start_balance'))}")
        v = _rule_view(cfg, st)
        if v:
            print(f"  firm floors: daily {_fmt_money(v['daily_floor'])} | max {_fmt_money(v['max_floor'])} "
                  f"| binding {_fmt_money(v['floor'])}"
                  + (f" | target {_fmt_money(v['target'])}" if v["target"] else ""))
            print(f"  internal floors: daily {_fmt_money(v['internal_daily'])} | max "
                  f"{_fmt_money(v['internal_max'])}")
            print(f"  room above internal floor after worst-case open risk: {_fmt_money(v['room'])}")
        g = st.get("engine", {}).get("guard", {})
        if g.get("halt_reason"):
            print(f"  HALTED: {g['halt_reason']}" + ("" if g.get("halt_perm") else f" until {g.get('halt_until')}")
                  + "   (clear with `propformer status --clear-halt`)")
        else:
            print("  halt: none")
        book = st.get("book", {})
        print(f"  open positions: {len(book)}")
        for sym, p in book.items():
            print(f"    {sym:<10} {p['side']:<5} qty {p['qty']:g} entry {p['entry_price']:.6g} stop "
                  f"{p['stop_price']:.6g} tp {p.get('tp_price') or '-'}")
        trades = TradeLog(tp).read()
        if len(trades):
            print(f"  closed trades: {len(trades)} | net pnl {_fmt_money(trades['pnl'].sum())} | "
                  f"win rate {(trades['pnl'] > 0).mean():.0%}")
    if not found:
        print("no state found - nothing has been run for this account yet "
              "(`propformer paper` or `propformer live` create it)")
    meta = cfg.artifacts_path("model", "meta.json")
    if meta.exists():
        m = json.loads(meta.read_text(encoding="utf-8"))
        print(f"\nmodel: {len(m.get('symbols', []))} symbols, {m.get('timeframe')}, trained until "
              f"{m.get('trained_until')}, {len(m.get('members', []))} member(s)")
    else:
        print("\nmodel: none trained yet")
    ok, reasons, _s = check_gate(cfg)
    print("go-live gate: " + ("PASSED" if ok else "not passed - " + "; ".join(reasons)))
    return 0


DEMO_OVERRIDES = {
    "data.source": "synthetic", "data.symbols": ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT"],
    "data.synthetic_bars": 6000, "data.synthetic_signal_strength": 0.3, "data.timeframe": "1h",
    "model.d_model": 32, "model.n_heads": 2, "model.temporal_layers": 1, "model.cross_layers": 1,
    "model.lookback": 48, "model.patch_len": 12, "model.patch_stride": 6,
    "features.regime_window": 240, "train.wf_folds": 2, "train.max_epochs": 3, "train.min_train_days": 90,
    "train.patience": 2, "train.device": "cpu", "train.n_seeds": 1, "train.sample_stride": 4,
    "backtest.mc_runs": 300, "backtest.challenge_start_every_days": 10, "backtest.challenge_max_days": 40,
}


def cmd_demo(args, cfg: Config) -> int:
    """Synthetic end-to-end run (data -> walk-forward -> final model -> backtest -> challenge)."""
    from .data.store import load_panel
    from .model.train import prepare_all, run_walk_forward, train_final

    root = Path(args.dir) if args.dir else Path(tempfile.mkdtemp(prefix="propformer_demo_"))
    root.mkdir(parents=True, exist_ok=True)
    try:
        dcfg = Config.load(None, overrides=[f"{k}={json.dumps(v)}" for k, v in DEMO_OVERRIDES.items()]
                           + list(args.set))
    except Exception as e:  # noqa: BLE001
        raise CliError(f"invalid demo configuration: {e}") from e
    dcfg.train.artifacts_dir = str(root / "artifacts")
    dcfg.backtest.report_dir = str(root / "artifacts" / "reports")
    dcfg.data.data_dir = str(root / "data")
    print(f"PropFormer demo (synthetic data with an injected signal) in {root}")
    t0 = time.time()
    panel = load_panel(dcfg)
    arrays = prepare_arrays(dcfg, panel)
    print(f"[1/4] data: {panel.T} bars x {panel.A} symbols")
    run_walk_forward(dcfg, panel, arrays)
    print(f"[2/4] walk-forward done ({time.time() - t0:.0f}s)")
    train_final(dcfg, panel, arrays)
    from propformer.backtest.pipeline import run_backtest, run_challenge

    _, bt = run_backtest(dcfg)
    print("[3/4] backtest:")
    _print_kv(bt, ["total_return_pct", "max_drawdown_pct", "n_trades", "win_rate", "profit_factor", "avg_r"])
    ch = run_challenge(dcfg)
    print("[4/4] challenge simulation:")
    _print_kv(ch, ["oos_n_trades", "oos_profit_factor", "pass_rate_all", "recommended_risk_pct"])
    print(f"demo finished in {time.time() - t0:.0f}s. Artifacts: {root}")
    print("(synthetic data: this only validates the pipeline, it says nothing about real markets)")
    return 0


def _find_data_dir(given: str) -> str:
    """Use `given` if it holds cached data, else search parent directories for a `data/` dir (worktrees)."""
    for base in (Path.cwd(), *Path.cwd().parents):
        cand = base / given if not Path(given).is_absolute() else Path(given)
        if (cand / "binance_vision").exists():
            return str(cand)
    return given


def cmd_research_bos(args, cfg: Config) -> int:
    from .research.bos_study import run_study
    run_study(args.timeframes, args.split, args.out, symbols=args.symbols,
              data_dir=_find_data_dir(args.data_dir or cfg.data.data_dir))
    return 0


def cmd_research_vp(args, cfg: Config) -> int:
    from .research.vp_study import run_study
    run_study(args.split, args.out, symbols=args.symbols,
              data_dir=_find_data_dir(args.data_dir or cfg.data.data_dir))
    return 0


def cmd_research_map(args, cfg: Config) -> int:
    from .research.map_study import HOLDOUT_START, run_map_study
    import pandas as pd
    if not args.allow_holdout and (cfg.data.end is None or pd.Timestamp(cfg.data.end) > pd.Timestamp(HOLDOUT_START)):
        print(f"refusing to run: data.end={cfg.data.end} reaches the reserved holdout (>= {HOLDOUT_START}); "
              "set data.end=2026-06-01 or pass --allow-holdout")
        return 2
    cfg = cfg.model_copy(deep=True)
    cfg.market_map.enabled = True
    cfg.market_map.forecast = True
    run_map_study(cfg, args.split, args.out, allow_holdout=args.allow_holdout)
    return 0


# --------------------------------------------------------------------------- parser / main
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="propformer", description="Prop-firm-rule-aware transformer trading system for crypto perpetuals.",
        epilog=EPILOG, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None, metavar="PATH",
                   help=f"main YAML config (default: {DEFAULT_CONFIG} if it exists)")
    p.add_argument("--firm", default=None, metavar="PATH", help="firm-rules YAML preset (overrides the config's)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override a config value, e.g. --set risk.base_risk_pct=0.4 (repeatable)")
    p.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = p.add_subparsers(dest="command", required=True, metavar="<command>")

    c = sub.add_parser("init-config", help="write a fully expanded config file")
    c.add_argument("-o", "--output", default="propformer.yaml")
    c.add_argument("--overwrite", action="store_true")
    c.set_defaults(fn=cmd_init_config)
    sub.add_parser("download", help="download historical data").set_defaults(fn=cmd_download)
    c = sub.add_parser("train", help="walk-forward evaluation + final model")
    g = c.add_mutually_exclusive_group()
    g.add_argument("--wf-only", action="store_true", help="only the walk-forward (OOS predictions)")
    g.add_argument("--final-only", action="store_true", help="only the final model")
    c.set_defaults(fn=cmd_train)
    c = sub.add_parser("explain-map", help="what the model reads off the market map at one bar (PNG + ranking)")
    c.add_argument("--symbol", required=True)
    c.add_argument("--time", default=None, help="ISO timestamp of the bar (default: last)")
    c.add_argument("--out", default="artifacts/explain")
    c.set_defaults(fn=cmd_explain_map)
    sub.add_parser("backtest", help="continuous out-of-sample backtest").set_defaults(fn=cmd_backtest)
    sub.add_parser("challenge", help="rolling challenge simulation + Monte-Carlo risk sweep"
                   ).set_defaults(fn=cmd_challenge)
    c = sub.add_parser("paper", help="paper trading on live prices")
    c.add_argument("--signals-only", action="store_true",
                   help="paper account + notifications with exact size/stop/TP for manual execution")
    c.set_defaults(fn=cmd_paper)
    c = sub.add_parser("live", help="LIVE trading with real orders (go-live gate applies)")
    c.add_argument("--i-accept-the-risk", action="store_true", help="required: confirm real money is at risk")
    c.add_argument("--force", action="store_true", help="bypass the go-live gate (not recommended)")
    c.set_defaults(fn=cmd_live)
    c = sub.add_parser("status", help="show account rule state, floors, halts, positions, model and gate status")
    c.add_argument("--clear-halt", action="store_true", help="clear a guard halt in the persisted state (asks first)")
    c.add_argument("--reset-account", action="store_true",
                   help="archive the state files (*.bak) so a new phase/account starts fresh (asks first)")
    c.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    c.set_defaults(fn=cmd_status)
    c = sub.add_parser("demo", help="synthetic end-to-end run in a temporary directory")
    c.add_argument("--dir", default=None, help="keep artifacts here instead of a temp directory")
    c.set_defaults(fn=cmd_demo)
    c = sub.add_parser("research-bos", help="research: BOS retest-and-continuation study")
    c.add_argument("--timeframes", nargs="+", default=["1h", "4h"])
    c.add_argument("--split", default="2025-01-01", help="DEV < split <= VAL")
    c.add_argument("--out", default="artifacts/research/bos")
    c.add_argument("--symbols", nargs="+", default=None)
    c.add_argument("--data-dir", default=None, help="cached data dir (default: config data.data_dir)")
    c.set_defaults(fn=cmd_research_bos)
    c = sub.add_parser("research-vp", help="research: fixed-range volume-profile strategy study")
    c.add_argument("--split", default="2025-01-01", help="DEV < split <= VAL")
    c.add_argument("--out", default="artifacts/research/vp")
    c.add_argument("--symbols", nargs="+", default=None)
    c.add_argument("--data-dir", default=None, help="cached data dir (default: config data.data_dir)")
    c.set_defaults(fn=cmd_research_vp)
    c = sub.add_parser("research-map", help="research: what the market map says about where price goes")
    c.add_argument("--split", default="2025-01-01", help="DEV < split <= VAL")
    c.add_argument("--out", default="artifacts/research/map")
    c.add_argument("--allow-holdout", action="store_true", help="allow data.end beyond 2026-06-01 (reserved holdout)")
    c.set_defaults(fn=cmd_research_map)
    return p


def main(argv: Optional[list[str]] = None) -> int:
    """Console entry point. Returns the exit code (and exits with it when run as a process)."""
    from_process = argv is None
    for stream in (sys.stdout, sys.stderr):  # Windows consoles may use a legacy codepage
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    args = build_parser().parse_args(argv)
    setup_logging("DEBUG" if args.verbose else "INFO")
    fn: Callable = args.fn
    try:
        cfg = load_config(args)
        for w in cfg.sanity_warnings():
            print(f"WARNING: {w}", file=sys.stderr)
        rc = int(fn(args, cfg) or 0)
    except CliError as e:
        print(f"error: {e}", file=sys.stderr)
        rc = 2
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        rc = 130
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        rc = 2
    except ImportError as e:
        if "backtest" in str(e):
            print(f"error: backtest module unavailable: {e}", file=sys.stderr)
            rc = 2
        else:
            raise
    if from_process:
        sys.exit(rc)
    return rc


if __name__ == "__main__":  # pragma: no cover
    main()
