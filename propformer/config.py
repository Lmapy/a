"""PropFormer configuration schema — the single source of truth for every tunable.

Load with::

    cfg = Config.load("configs/default.yaml",
                      firm="configs/firms/two_step_10_5.yaml",
                      overrides=["train.max_epochs=5", "risk.base_risk_pct=0.4"])

Units: every field ending in ``_pct`` is in PERCENT (5.0 == 5 %).
Fees and slippage are FRACTIONS (0.00055 == 0.055 %).
Precedence: schema defaults < main YAML < firm preset YAML < ``overrides``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


# --------------------------------------------------------------------------- data
class DataConfig(_Base):
    source: Literal["binance_vision", "ccxt", "synthetic"] = "binance_vision"
    ccxt_exchange: str = "bybit"  # used when source == "ccxt"
    symbols: list[str] = Field(default_factory=lambda: [
        "BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "BNBUSDT",
        "DOGEUSDT", "ADAUSDT", "AVAXUSDT", "LINKUSDT", "LTCUSDT",
    ])
    timeframe: str = "1h"
    start: str = "2021-01-01"  # UTC date, inclusive
    end: Optional[str] = None  # UTC date, exclusive; None = latest available
    data_dir: str = "data"
    download_workers: int = 8
    # synthetic source (pipeline validation / tests)
    synthetic_bars: int = 20_000
    synthetic_seed: int = 7
    synthetic_signal_strength: float = 0.0  # >0 injects a learnable, causal signal

    @field_validator("start", "end", mode="before")
    @classmethod
    def _date_to_str(cls, v: Any) -> Any:
        # YAML turns unquoted 2021-01-01 into a date object; accept both forms.
        return v.isoformat() if hasattr(v, "isoformat") else v


class FeatureConfig(_Base):
    vol_window: int = 72  # bars for the realised-vol normaliser
    long_window: int = 168  # bars for volume / long-trend stats
    regime_window: int = 720  # bars for the vol-regime z-score
    ema_span: int = 48
    clip: float = 5.0
    # Market-structure inputs (swing points / break of structure, see docs/BOS_RETEST.md).
    # Off by default: enable only if the walk-forward shows they help.
    structure: bool = False
    structure_ks: list[int] = Field(default_factory=lambda: [10, 20])  # pivot strengths in bars
    trend_ema_fast: int = 50
    trend_ema_slow: int = 200


class LabelConfig(_Base):
    """Triple-barrier labels for the EXACT trade structure the strategy executes."""

    atr_period: int = 24
    tp_atr_mult: float = 3.0
    sl_atr_mult: float = 1.5
    horizon_bars: int = 48  # time barrier; also the live max holding period

    @property
    def tp_r(self) -> float:
        """Take-profit distance expressed in R (multiples of the stop distance)."""
        return self.tp_atr_mult / self.sl_atr_mult


# --------------------------------------------------------------------------- model
class ModelConfig(_Base):
    kind: Literal["transformer", "linear"] = "transformer"  # linear = honest baseline
    lookback: int = 168
    patch_len: int = 12
    patch_stride: int = 6
    d_model: int = 96
    n_heads: int = 4
    temporal_layers: int = 3
    cross_layers: int = 2
    ff_mult: int = 2
    dropout: float = 0.15
    use_asset_embedding: bool = True
    map_layers: int = 1  # transformer layers in the market-map reader (used when market_map.enabled)


class MapConfig(_Base):
    """The market map: a price-axis picture of volume profiles and structure levels.

    At every decision bar each asset gets ``bins`` price slots spanning
    close +/- ``span_atr`` x ATR (ATR = labels.atr_period on the main timeframe).
    Layers per slot: rolling volume profiles for each window, time-at-price over
    ``tpo_window``, and swing-structure levels (unbroken highs/lows, flipped levels).
    """

    enabled: bool = False
    fine_timeframe: str = "30m"  # candles used to build the intraday profiles
    bins: int = 48
    span_atr: float = 6.0
    windows: list[str] = Field(default_factory=lambda: ["4h", "1d", "7d", "30d"])
    tpo_window: Optional[str] = "7d"  # time-at-price layer; None disables it
    structure_ks: list[int] = Field(default_factory=lambda: [5, 10])  # swing strengths (main bars)
    level_decay_bars: int = 60  # structure-level weight decays as exp(-age / this)
    max_levels: int = 20  # most recent levels kept per type
    # Forecast head: also predict, on the same price grid, where price will / will not go over the
    # next labels.horizon_bars bars (touch probability + time-at-price per bin). Works with the map
    # enabled (head also sees the bin tokens) or disabled (head sees the asset representation only).
    forecast: bool = False
    forecast_weight: float = 0.5  # weight of the forecast loss next to the trade loss
    forecast_calibrate: bool = True  # shrink forecasts toward the train climatology (lambda fitted on validation)
    forecast_kind: Literal["bins", "reach"] = "bins"  # "reach": log-normal reach of the high / low (touch curve)
    importance: bool = False  # out-of-sample permutation importance of the map layers (needs enabled)


class TrainConfig(_Base):
    device: Literal["auto", "cpu", "cuda", "mps"] = "auto"
    batch_size: int = 128
    lr: float = 3e-4
    weight_decay: float = 0.05
    max_epochs: int = 30
    patience: int = 5
    warmup_steps: int = 200
    grad_clip: float = 1.0
    label_smoothing: float = 0.05
    reg_loss_weight: float = 0.25
    asset_dropout: float = 0.1
    sample_stride: int = 1  # train on every k-th timestamp (speed knob)
    val_frac: float = 0.15
    embargo_bars: int = 24
    wf_folds: int = 4
    min_train_days: int = 365
    n_seeds: int = 1  # ensemble size (members' probabilities are averaged)
    # Epochs for the final (deployment) model. None = median best epoch of the walk-forward
    # folds (artifacts/wf_report.json), so the deployed model is trained like the evaluated
    # ones; 0 = early stopping on the final validation slice; N = exactly N epochs.
    final_epochs: Optional[int] = None
    num_workers: int = 0  # keep 0 on Windows
    seed: int = 42
    threads: int = 0  # torch.set_num_threads; 0 = torch default
    artifacts_dir: str = "artifacts"


# --------------------------------------------------------------------------- trading
class CostConfig(_Base):
    taker_fee: float = 0.00055
    maker_fee: float = 0.0002
    slippage: float = 0.0002  # adverse fraction on every market fill
    stop_slippage: float = 0.0005  # extra adverse fraction on stop-market fills
    tp_is_maker: bool = False  # True if TP rests as a limit order
    include_funding: bool = True


class StrategyConfig(_Base):
    ev_source: Literal["cls", "reg", "blend"] = "cls"
    min_ev_r: float = 0.10  # min expected value per trade in R, AFTER costs
    min_p_tp: float = 0.35
    max_new_trades_per_bar: int = 2
    allow_long: bool = True
    allow_short: bool = True
    exit_on_flip: bool = True
    flip_ev_r: float = 0.25  # opposite-side EV needed to exit early
    cooldown_bars: int = 3  # no re-entry on a symbol for N bars after a stop-out


class RiskConfig(_Base):
    """Our INTERNAL risk layer. Always stricter than the firm's rules."""

    mode: Literal["challenge", "funded"] = "challenge"
    phase_index: int = 0  # challenge phase of the account (0-based)
    base_risk_pct: float = 0.5  # % of initial balance at stake per trade (challenge)
    funded_risk_pct: float = 0.25  # per-trade risk once funded
    max_risk_pct: float = 1.0  # hard per-trade cap
    max_open_risk_pct: float = 2.0  # cap on summed planned risk of open positions
    daily_loss_buffer: float = 0.6  # only use 60 % of the firm's daily allowance
    max_loss_buffer: float = 0.75  # only use 75 % of the firm's max-loss allowance
    soft_daily_stop_pct: Optional[float] = 2.0  # flat + halt for the day after this daily loss
    daily_profit_cap_pct: Optional[float] = None  # flat + halt for the day after this gain
    slippage_buffer_mult: float = 1.5  # worst-case stop loss = planned loss * this
    dd_scaling_gamma: float = 1.0
    min_risk_scale: float = 0.25
    target_glide: bool = True  # near the target, risk only what one win needs
    target_cushion_pct: float = 0.1  # flatten once equity >= target + this cushion
    max_positions: int = 4
    max_same_direction: int = 3
    max_leverage: float = 5.0  # gross notional / equity
    post_target_mode: Literal["micro", "stop"] = "micro"
    micro_risk_pct: float = 0.05
    min_notional: float = 10.0  # skip orders smaller than this (quote ccy)


# --------------------------------------------------------------------------- firm
class PhaseRules(_Base):
    name: str = "phase1"
    profit_target_pct: Optional[float] = 10.0  # None => no target (funded stage)
    daily_loss_pct: float = 5.0
    # amount = pct * (initial balance | day-start reference); floor = reference - amount
    daily_loss_basis: Literal["initial", "day_start"] = "initial"
    daily_loss_reference: Literal["balance", "equity", "max_balance_equity"] = "balance"
    max_loss_pct: float = 10.0
    max_loss_type: Literal["static", "trailing_intraday", "trailing_eod"] = "static"
    max_loss_basis: Literal["initial", "peak"] = "initial"  # trailing distance basis
    trailing_lock_at_initial: bool = True  # trailing floor never rises above initial
    min_trading_days: int = 0
    max_calendar_days: Optional[int] = None  # None = no time limit


def _default_phases() -> list[PhaseRules]:
    return [
        PhaseRules(name="phase1", profit_target_pct=10.0, min_trading_days=5),
        PhaseRules(name="phase2", profit_target_pct=5.0, min_trading_days=5),
    ]


class FirmRules(_Base):
    """The prop firm's rulebook. ALWAYS verify against your firm's current terms."""

    name: str = "generic-two-step"
    account_size: float = 100_000.0
    timezone: str = "UTC"  # timezone of the daily reset
    reset_hour: int = 0  # local hour of the daily reset
    phases: list[PhaseRules] = Field(default_factory=_default_phases)
    funded: PhaseRules = Field(
        default_factory=lambda: PhaseRules(name="funded", profit_target_pct=None)
    )
    max_leverage: Optional[float] = None  # firm cap on gross notional / equity
    max_risk_per_trade_pct: Optional[float] = None  # firm cap on loss-at-stop per trade
    stop_loss_required: bool = True
    allowed_symbols: Optional[list[str]] = None
    max_open_positions: Optional[int] = None
    hedging_allowed: bool = False
    weekend_holding_allowed: bool = True
    min_trade_duration_sec: Optional[int] = None
    consistency_max_day_share: Optional[float] = None  # e.g. 0.4 (fraction)
    notes: str = ""


# --------------------------------------------------------------------------- run modes
class ExecutionConfig(_Base):
    exchange: str = "bybit"  # ccxt id used for live data + orders
    testnet: bool = False
    account_name: str = "default"  # state file name; one process per account
    api_key_env: str = "PF_API_KEY"
    api_secret_env: str = "PF_API_SECRET"
    api_password_env: str = "PF_API_PASSWORD"  # OKX / Bitget passphrase
    margin_mode: Literal["isolated", "cross"] = "cross"
    leverage: int = 10  # exchange leverage setting (margin only; risk comes from sizing)
    bar_delay_sec: int = 20  # wait after bar close before fetching data
    guard_interval_sec: int = 5  # equity / protection polling period
    history_bars: int = 1000  # bars fetched for live feature warm-up
    state_dir: str = "state"
    log_dir: str = "logs"
    paper_initial_balance: Optional[float] = None  # default: firm.account_size
    webhook_url: Optional[str] = None  # Discord/Slack-compatible webhook
    telegram_token_env: str = "PF_TELEGRAM_TOKEN"
    telegram_chat_id_env: str = "PF_TELEGRAM_CHAT_ID"
    flatten_on_exit: bool = False
    # go-live gate (checked against the latest challenge report)
    gate_min_trades: int = 100
    gate_min_profit_factor: float = 1.10
    gate_min_pass_rate: float = 0.40


class BacktestConfig(_Base):
    initial_balance: Optional[float] = None  # default: firm.account_size
    challenge_start_every_days: int = 7
    challenge_max_days: int = 120  # cap per phase when the firm has no time limit
    funded_eval_days: int = 30
    mc_runs: int = 2000
    mc_block_days: int = 5
    mc_risk_grid: list[float] = Field(default_factory=lambda: [0.25, 0.5, 0.75, 1.0, 1.5, 2.0])
    mc_seed: int = 123
    report_dir: str = "artifacts/reports"


# --------------------------------------------------------------------------- root
def _deep_merge(base: dict, upd: dict) -> dict:
    out = dict(base)
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _apply_override(raw: dict, item: str) -> None:
    if "=" not in item:
        raise ValueError(f"override must look like key.sub=value, got {item!r}")
    key, val = item.split("=", 1)
    node = raw
    parts = key.strip().split(".")
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = yaml.safe_load(val)


class Config(_Base):
    data: DataConfig = Field(default_factory=DataConfig)
    features: FeatureConfig = Field(default_factory=FeatureConfig)
    labels: LabelConfig = Field(default_factory=LabelConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    market_map: MapConfig = Field(default_factory=MapConfig)
    train: TrainConfig = Field(default_factory=TrainConfig)
    costs: CostConfig = Field(default_factory=CostConfig)
    strategy: StrategyConfig = Field(default_factory=StrategyConfig)
    risk: RiskConfig = Field(default_factory=RiskConfig)
    firm: FirmRules = Field(default_factory=FirmRules)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    backtest: BacktestConfig = Field(default_factory=BacktestConfig)

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(
        cls,
        path: str | Path | None = None,
        firm: str | Path | None = None,
        overrides: list[str] | None = None,
    ) -> "Config":
        raw: dict[str, Any] = {}
        base_dir = Path(".")
        if path:
            p = Path(path)
            raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            base_dir = p.parent
        firm_path = firm or raw.pop("firm_preset", None)
        raw.pop("firm_preset", None)
        if firm_path:
            fp = Path(firm_path)
            if not fp.exists() and not fp.is_absolute():
                fp = base_dir / fp
            firm_raw = yaml.safe_load(fp.read_text(encoding="utf-8")) or {}
            raw["firm"] = _deep_merge(raw.get("firm", {}), firm_raw)
        for item in overrides or []:
            _apply_override(raw, item)
        return cls.model_validate(raw)

    def dump(self, path: str | Path) -> None:
        Path(path).write_text(
            yaml.safe_dump(self.model_dump(mode="json"), sort_keys=False), encoding="utf-8"
        )

    # ------------------------------------------------------------------ helpers
    @property
    def initial_balance(self) -> float:
        return float(self.backtest.initial_balance or self.firm.account_size)

    def phase_rules(self, mode: str | None = None, phase_index: int | None = None) -> PhaseRules:
        """Rules for the account's current stage (challenge phase N, or funded)."""
        mode = mode or self.risk.mode
        if mode == "funded":
            return self.firm.funded
        idx = self.risk.phase_index if phase_index is None else phase_index
        return self.firm.phases[idx]

    def artifacts_path(self, *parts: str) -> Path:
        return Path(self.train.artifacts_dir, *parts)

    def sanity_warnings(self) -> list[str]:
        """Human-readable warnings for risky or inconsistent settings."""
        w: list[str] = []
        r = self.risk
        for ph in [*self.firm.phases, self.firm.funded]:
            daily_room = ph.daily_loss_pct * r.daily_loss_buffer
            if r.max_open_risk_pct * r.slippage_buffer_mult > daily_room:
                w.append(
                    f"[{ph.name}] max_open_risk_pct*slippage_buffer_mult "
                    f"({r.max_open_risk_pct * r.slippage_buffer_mult:.2f}%) exceeds internal daily "
                    f"room ({daily_room:.2f}%); entries will be clipped by the budget check."
                )
        if self.firm.max_risk_per_trade_pct is not None and r.max_risk_pct > self.firm.max_risk_per_trade_pct:
            w.append("risk.max_risk_pct exceeds firm.max_risk_per_trade_pct; firm cap will apply.")
        if self.firm.allowed_symbols:
            bad = [s for s in self.data.symbols if s not in self.firm.allowed_symbols]
            if bad:
                w.append(f"symbols not allowed by firm: {bad}")
        if self.model.lookback < self.model.patch_len:
            w.append("model.lookback must be >= model.patch_len")
        return w
