# PropFormer — Design Specification

A local, prop-firm-rule-aware trading system for crypto **perpetual futures**.
A multi-asset transformer forecasts the outcome of one specific trade structure
(stop / take-profit / time limit) for every symbol. A risk core turns those
forecasts into orders under the firm's rules. The same core drives backtests,
challenge simulations, paper trading and live trading.

> No model can guarantee passing a challenge. This system optimises the
> *probability* of passing, makes rule breaches mechanically near-impossible,
> and tells the truth about whether there is an edge before any capital is
> risked (go-live gate, §5.9).

---

## 1. Design principles

1. **Survival first.** Every position has an exchange-side stop. New risk is
   admitted only if the worst case (all stops hit with 1.5× slippage, plus
   fees) keeps equity above *internal* floors that are stricter than the
   firm's (§5.7).
2. **One decision core.** `DecisionEngine` + `RuleTracker` + `RiskGuard` are
   identical in backtest, challenge simulation, paper and live. The backtest
   only swaps the executor.
3. **Labels = the trade we execute.** The model predicts P(TP first), P(SL
   first) and P(timeout) for the exact ATR-based bracket the engine places,
   long and short. Expected value in R is then direct: `EV = p_tp·tp_R − p_sl − cost_R`.
4. **No look-ahead anywhere.** Features at bar *t* use data ≤ close of *t*.
   Entries fill at the open of *t+1*. Walk-forward folds are purged and embargoed.
5. **Honest evaluation.** Out-of-sample walk-forward predictions feed (a) a
   continuous backtest, (b) rolling challenge attempts from many start dates,
   and (c) a Monte-Carlo risk sweep. A linear baseline is available for comparison.
6. **Config-driven firm rules.** Daily loss (balance / equity / max-of-both,
   % of initial or of day-start), static / trailing-intraday / trailing-EOD
   max loss, targets, min days, time limits, leverage, per-trade risk caps,
   timezone resets.
7. **Desktop friendly.** Pure Python + PyTorch (CPU/CUDA/MPS). No services. Windows/macOS/Linux.

## 2. Architecture

```
            ┌──────────── data ─────────────┐
 Binance bulk (data.binance.vision) / ccxt / synthetic
            └──────────────┬────────────────┘
                     MarketPanel (T×A OHLCV + funding)
                           │
           features.build_features ──► X (T,A,F), avail (T,A)
           features.build_labels   ──► Labels (triple barrier, long & short)
                           │
         model.train: walk-forward (purged) ──► PredictionSet (OOS)  ──┐
         model.train: final fit ─────────────► artifacts/model/      │
                           │                                          │
                     model.Predictor (live)                           │
                           │                                          ▼
      ┌────────────────────┴──── DECISION CORE (shared) ─────────────────────┐
      │ strategy.signals  → TradeIntent (EV in R after costs)                 │
      │ strategy.sizing   → qty (risk %, DD scaling, target glide, caps)      │
      │ risk.rules        → RuleTracker (firm rules state machine)            │
      │ risk.guard        → RiskGuard (internal floors, budget, halts)        │
      │ strategy.engine   → DecisionEngine.on_bar(...) → [Action]            │
      └───────────────┬───────────────────────────────────┬─────────────────┘
                      │                                   │
        backtest.engine (simulated fills)        execution.live (LiveTrader)
        backtest.challenge / montecarlo          brokers: ccxt | paper | signals-only
        backtest.report                          state + notifications
```

## 3. Layout and file ownership

```
propformer/
  config.py   types.py   utils.py          # CORE CONTRACTS (orchestrator-owned; do not rewrite)
  data/       binance_vision.py ccxt_source.py store.py synthetic.py
  features/   engineering.py labels.py
  model/      dataset.py transformer.py train.py predictor.py
  strategy/   signals.py sizing.py engine.py
  risk/       rules.py guard.py
  backtest/   engine.py challenge.py montecarlo.py report.py
  execution/  broker.py ccxt_broker.py paper_broker.py state.py live.py notify.py
  cli.py  __main__.py
configs/default.yaml  configs/firms/*.yaml
tests/test_*.py
```

Shared-file rule: implementation agents must NOT rewrite `config.py`, `types.py`
or `utils.py`. If a knob is missing, use a module-level constant and report it.

## 4. Conventions

- Python ≥ 3.10, type hints, `from __future__ import annotations`, docstrings on public API.
- `get_logger(__name__)` from `utils` for logging; no prints outside the CLI.
- Times: `pd.Timestamp` tz-aware UTC. **pandas 3 uses microsecond resolution by
  default — never call `.asi8`/`.view("int64")` without `.as_unit("ns")` first.**
- Firm-day boundaries: `utils.firm_day_key(ts, firm.timezone, firm.reset_hour)`, `utils.next_reset(...)`.
- Symbols internally like `BTCUSDT`; ccxt symbols via `utils.to_ccxt_symbol`.
- Percent fields `*_pct` are percent units; fees/slippage are fractions.
- Arrays: `(T, A)` and `(T, A, F)`; float64 for prices/money, float32 for model tensors.
- Tests: pytest, fast (< 60 s per file), deterministic seeds, no network
  (network code tested with fakes/mocks). Mark anything slower `@pytest.mark.slow`.

## 5. Module specifications

### 5.1 Data (`propformer/data/`)

**binance_vision.py** — free bulk history, no API key.
- Klines monthly: `https://data.binance.vision/data/futures/um/monthly/klines/{SYM}/{TF}/{SYM}-{TF}-{YYYY}-{MM}.zip`;
  current month via daily files `.../daily/klines/{SYM}/{TF}/{SYM}-{TF}-{YYYY}-{MM}-{DD}.zip`.
- Funding monthly: `.../monthly/fundingRate/{SYM}/{SYM}-fundingRate-{YYYY}-{MM}.zip`
  (CSV columns `calc_time,funding_interval_hours,last_funding_rate`).
- Kline CSV columns: `open_time,open,high,low,close,volume,close_time,quote_volume,count,taker_buy_volume,taker_buy_quote_volume,ignore`;
  some files have a header row, older ones do not (detect). Times are ms (treat values > 1e14 as µs).
- `download_binance_vision(symbols, timeframe, start, end, data_dir, workers=8) -> None`:
  parallel (ThreadPoolExecutor) `requests` with retry/backoff; 404 = month not listed (skip);
  manifest `{data_dir}/binance_vision/_manifest.json` so reruns are incremental; always refresh
  the two most recent months. Writes
  `{data_dir}/binance_vision/{TF}/{SYM}.parquet` (UTC DatetimeIndex `open_time`; float columns
  open, high, low, close, volume) and `{data_dir}/binance_vision/funding/{SYM}.parquet`
  (UTC index, column `rate`).

**ccxt_source.py**
- `make_exchange(exchange_id, api_key=None, secret=None, password=None, testnet=False) -> ccxt.Exchange`
  (`enableRateLimit`, swap/linear default type; `set_sandbox_mode(True)` when testnet).
- `download_ccxt(exchange_id, symbols, timeframe, start, end, data_dir) -> None` — paginated
  `fetch_ohlcv` + `fetch_funding_rate_history` (if supported) into the same layout under
  `{data_dir}/ccxt_{exchange_id}/`.
- `fetch_recent_panel(exchange, symbols, timeframe, n_bars, now=None) -> MarketPanel` — last
  `n_bars` **closed** bars per symbol (drop the in-progress bar), paginating as needed; recent
  funding best-effort (zeros on failure). Used by the live feed.

**store.py**
- `download(cfg: Config) -> None` dispatches by `cfg.data.source` (synthetic: no-op).
- `load_panel(cfg: Config) -> MarketPanel` reads the parquet cache (clear error telling the user
  to run `propformer download` if missing), trims to `[data.start, data.end)`, builds via
  `MarketPanel.from_frames`; synthetic source calls `generate_synthetic_panel`.

**synthetic.py**
- `generate_synthetic_panel(symbols, timeframe="1h", n_bars=20000, start="2020-01-01", seed=7, signal_strength=0.0) -> MarketPanel`.
- GARCH-like vol clustering, a market factor (first symbol) with betas 0.6–1.2 for the others,
  Student-t(4) shocks, lognormal volume correlated with |return|, funding every 8 h (00/08/16 UTC)
  ≈ 1e-4 + noise correlated with recent returns. Last symbol is NaN for the first 10 % of bars.
- `signal_strength > 0` adds a **causal** predictable drift: each return gets
  `+ signal_strength * sigma_t * z_{t-1}`, where `z` is a clipped normalised 12-bar momentum
  computed from past closes. With 0 the market is unpredictable (used to prove the pipeline
  does not hallucinate an edge).

### 5.2 Features and labels (`propformer/features/`)

**engineering.py**
- `FEATURE_NAMES: list[str]`; `build_features(panel, cfg: FeatureConfig) -> tuple[np.ndarray, np.ndarray]`
  returns `X` float32 `(T, A, F)` (finite, clipped to ±cfg.clip) and `avail` bool `(T, A)`
  (bar valid and all features computable). Strictly causal (trailing windows only). Features,
  per asset with σ = rolling std of 1-bar log returns over `vol_window`:
  `r1/σ`, `r4/(σ√4)`, `r24/(σ√24)`, `r168/(σ√168)`, `log(H/L)/σ`, close-location-value
  `2(C−L)/(H−L)−1`, `log(C/O)/σ`, volume z-score of log volume over `long_window`,
  `log(σ_24/σ_vol_window)`, z-score of log σ over `regime_window`, `(C−EMA_span)/(σ·√span·C)`
  (trend distance, in σ units), funding (last settled rate ×1e4, forward-filled, causal), funding
  sum over the last 72 bars ×1e4, hour-of-day sin/cos, day-of-week sin/cos.
- `compute_atr(panel, period) -> np.ndarray (T, A)`: simple rolling mean of true range
  (`max(H−L, |H−C₋₁|, |L−C₋₁|)`), `min_periods=period`, known at close of t.

**labels.py** — `build_labels(panel, cfg: LabelConfig) -> Labels` (see `types.Labels`).
For every (t, a): decision at close of t, entry `E = open[t+1]`, `d_sl = sl_atr_mult·ATR_t`,
`d_tp = tp_atr_mult·ATR_t`. Long: SL = E−d_sl, TP = E+d_tp (short mirrored). Walk bars
j = t+1 … t+H (H = `horizon_bars`):
1. j > t+1 and open[j] beyond SL → exit at open[j] (gap), class SL, R = signed move / d_sl.
2. j > t+1 and open[j] beyond TP → exit at open[j], class TP.
3. low/high touches SL → class SL, R = −1 (**SL checked before TP: same-bar ties are losses**).
4. high/low touches TP → class TP, R = tp_R.
5. none by j = t+H → class TIMEOUT, R = (close[t+H] − E)/d_sl (signed).
Invalid (cls −1, R NaN) if ATR_t not finite/≤0, t+H ≥ T, or any bar t+1…t+H is missing.
Gross R (no costs). Vectorise over T×A, loop over the H steps.

### 5.3 Dataset and splits (`propformer/model/dataset.py`)

- `class WindowDataset(torch.utils.data.Dataset)`: `__init__(X, avail, labels: Labels|None, t_indices, lookback, asset_dropout=0.0, train=False)`.
  Item for timestamp t: `x` float32 `(A, L, F)` = X[t−L+1 … t]; `asset_mask` bool `(A,)` =
  avail[t] and ≥ 90 % of the window available (precompute with a cumulative sum);
  `label_mask = asset_mask & labels.valid[t]`; `y_long, y_short` int64 (−1→0 where masked);
  `r_long, r_short` float32 (NaN→0 where masked); `t` int64. Train mode with `asset_dropout`
  randomly drops assets from `asset_mask`/`label_mask`, keeping ≥ 1.
  Constructor filters `t_indices` to t ≥ L−1 with any `asset_mask` (and, when labels are
  given, any `label_mask`).
- `@dataclass Fold(train_idx, val_idx, test_idx)` (np.int64 positions into the panel index).
- `walk_forward_splits(n_bars, bars_per_day, cfg: TrainConfig, horizon, lookback) -> list[Fold]`:
  usable range starts at `s0 = lookback`. Test span `[s0 + min_train_days·bars_per_day, n_bars)`
  split into `wf_folds` contiguous equal segments. For fold k with test `[ts, te)`:
  gap = `horizon + embargo_bars`; pre-test range `[s0, ts − gap)`; val = its last `val_frac`;
  train = everything before `val_start − gap`. Expanding window.
- `final_split(n_bars, bars_per_day, cfg, horizon, lookback) -> Fold` (empty test; val = last
  `val_frac` of `[s0, n_bars − horizon)`, train ends `gap` before val).

### 5.4 Model (`propformer/model/transformer.py`)

`PropFormer(n_features, n_assets, cfg: ModelConfig)`;
`forward(x (B,A,L,F), asset_mask (B,A) bool) -> {"long_logits" (B,A,3), "short_logits" (B,A,3), "long_r" (B,A), "short_r" (B,A)}`.
1. **Patch embedding** (PatchTST-style, channel-shared): N = (L−P)//S + 1 patches (aligned so the
   last patch ends at t) of P·F values → Linear → d_model; + learned positional embedding; +
   asset embedding if `use_asset_embedding`; dropout.
2. **Temporal encoder**: (B·A, N, d) → pre-LN `TransformerEncoder` (`batch_first=True`,
   `norm_first=True`, GELU, ff = ff_mult·d, `temporal_layers`, `enable_nested_tensor=False`) →
   concat(last token, mean token) → Linear → h_t (B, A, d).
3. **Cross-asset encoder**: tokens h_t (+ asset embedding) → `cross_layers` encoder with
   `src_key_padding_mask = ~asset_mask` (rows with no valid asset: unmask all to avoid NaN) →
   h_x (B, A, d). Captures market-wide regime and lead–lag (BTC → alts).
4. **Heads** on concat(h_t, h_x): LayerNorm → MLP(2d→d→3) for long and for short logits;
   Linear(2d→1) regression heads for long_r and short_r.
`LinearBaseline` — same signature, uses last-bar features and the window mean (honest baseline).
`build_model(cfg: ModelConfig, n_features, n_assets) -> nn.Module` (kind transformer | linear).
Default size ≈ 0.4 M parameters (CPU-trainable).

### 5.5 Training (`propformer/model/train.py`) and inference (`predictor.py`)

- `prepare_arrays(cfg, panel=None) -> (panel, X, avail, labels)`.
- Normaliser: per-feature mean/std over training timestamps & available assets; apply
  `(X−μ)/σ` then clip ±`features.clip`. Stored with the model.
- `train_one(cfg, X, avail, labels, fold, seed) -> TrainedModel` (dataclass: `state_dict`,
  `norm_mean`, `norm_std`, `temp_long`, `temp_short`, `history`, `best_epoch`, `val_metrics`).
  AdamW, linear warm-up + cosine decay, grad clipping, early stopping on validation loss
  (restore best). Loss = CE_long + CE_short (label smoothing, masked by `label_mask`) +
  `reg_loss_weight`·(SmoothL1 on R clipped to [−1.5, tp_R+0.5]). Per-epoch log: train/val loss,
  val accuracy, and val EV of the top-decile predicted trades (diagnostic).
  After training fit **temperature scaling** per head on validation logits (LBFGS on log T,
  T clamped to [0.5, 5]).
- `predict_arrays(models, X, avail, t_indices, lookback, device, batch_size) -> (p_long, p_short, r_long, r_short)`
  — ensemble average of temperature-scaled softmax; NaN where the asset is masked.
- `run_walk_forward(cfg, panel=None) -> PredictionSet`: per fold × `n_seeds` → OOS predictions on
  test indices → `artifacts/oos_predictions.npz` + `artifacts/wf_report.json` (per-fold dates,
  epochs, val/test loss & accuracy, calibration, quick OOS trade stats: count and mean net R of
  trades passing the strategy filters).
- `train_final(cfg, panel=None) -> Path`: `final_split`, `n_seeds` members →
  `artifacts/model/member_{k}.pt` + `meta.json` (symbols, timeframe, feature names, feature /
  label / model config, normaliser and temperatures per member, trained_until, version).
- `Predictor.load(model_dir)`; attributes `symbols`, `timeframe`, `lookback`, `label_cfg`,
  `required_history` (= lookback + regime_window + vol_window + 24);
  `predict_last(panel) -> dict[str, SymbolPrediction]` (reorders/selects panel symbols, missing →
  masked); `predict_panel(panel) -> PredictionSet`.

### 5.5b Forecast head: "where will price go" (`features/future_map.py`, `market_map.forecast`)

Off by default. On the SAME price grid as the input map (centre `close_t`, unit `ATR_t`, `bins` slots over
+/- `span_atr`; the ATR/centre come from `market_map.atr_and_computable`, `bin_offsets_atr` lives there too) the
model forecasts what price does over the next `H = labels.horizon_bars` main bars. Works with the map enabled
(the head also sees the encoded bin tokens) or disabled (asset representation + learned bin embeddings only).

* **Targets** (`build_future_targets`, cached as `<data_dir>/cache/future_<hash>.npz`): `reach_up/dn` = (max high /
  min low of bars t+1..t+H vs `close_t`) / ATR_t; `occ` (T, A, bins+2) = time-at-price from FINE bars opened at or
  after the close of t and closed by the close of t+H, each bar weight 1 spread uniformly over [low, high] on the
  map's bin edges (slot 0 below -span, slots 1..bins the grid, slot bins+1 above), normalised to 1;
  `ok` = finite reach and >= 80 % of the expected fine bars. Nothing but `close_t`/`ATR_t` comes from the past.
  The forecast `ok` is NOT ANDed into `avail`; the batch mask is `fut_mask = ok & asset available`.
* **Head** (`MapForecastHead`): per bin `u_j = Linear(z) + pos_j (+ bin token_j)` -> LayerNorm -> GELU -> Linear(2):
  a touch logit and an occupancy logit per bin; below/above overflow logits come from `Linear(z)`.
* **Loss**: touch target_j = bin centre inside [-reach_dn, reach_up] (BCE over bins) + occupancy cross-entropy,
  masked by `fut_mask`; `loss += market_map.forecast_weight * (touch + occ)`. Early stopping, validation and
  temperature fitting use the trade loss only, so runs stay comparable with the baseline. The per-bin touch base
  rate and mean occupancy of each model's TRAIN split are saved in `meta.json` (`forecast_clim_touch/occ`).
* **Walk-forward metrics** (`wf_report.json`, per fold under `"forecast"`, fold mean in `meta.forecast`): Brier skill
  vs the train climatology for touch (`touch_bss`, `touch_bss_near` for |offset| <= 3 ATR), occupancy cross-entropy
  skill (`occ_skill`), and for k = 1, 2, 3 ATR the AUC (`auc_up{k}`, `auc_dn{k}`) and `dir_corr{k}` of
  (p_up - p_dn) vs (touched_up - touched_dn). With `market_map.importance` each map layer (and "ALL") is shuffled
  across the test samples of every asset (fixed seed) and the increase of the trade loss, touch Brier and occupancy
  CE is stored per fold under `"importance"`.
* **Calibration** (`market_map.forecast_calibrate`, default on): out of sample the raw head was worse than the
  climatology (over-confident). After early stopping, `train_one` collects the VALIDATION split forecasts and fits
  `lambda_touch` in {0, 0.05, .., 1} minimising the masked Brier of `lam * p_model + (1 - lam) * clim_touch`, and
  (bins kind) `lambda_occ` minimising the occupancy CE of `lam * softmax(occ) + (1 - lam) * clim_occ`
  (`model/forecast.py`). One shared function (`forecast_probs`) returns the calibrated forecast for metrics,
  importance, `Predictor` and explain-map. `wf_report` reports the calibrated numbers under the usual names, the
  uncalibrated ones as `touch_bss_raw`, `touch_bss_near_raw`, `occ_skill_raw`, plus `lambda_touch` / `lambda_occ`.
  Saved in `meta.json` as `forecast_lambda_touch/occ` (and per member); old models load with lambda = 1.
* **Reach kind** (`market_map.forecast_kind = "reach"`, default `"bins"`): few degrees of freedom, monotone by
  construction. `Linear(2d -> d) -> GELU -> Dropout -> Linear(d -> 4)` on the same `z` gives `reach_mu`,
  `reach_logsig` (log sigma clamped to [log 0.05, log 3]) for [up, dn] of `y = log(max(reach, 0) + 0.1)`; loss =
  masked Gaussian NLL (mean over sides) x `forecast_weight`, no occupancy loss. P(touch) at bin centre k > 0 is
  `1 - Phi((log(k + 0.1) - mu_up) / sigma_up)` (dn side for k < 0, |k|), so it never increases with |k|. The map
  reaches the head only through `z`. Same metrics / lambda_touch calibration / importance / predictor; no
  occupancy outputs (`occ_*` metrics omitted, `SymbolPrediction.occ` None, explain shows the touch curve only).
  `forecast_kind` is saved in `meta.json` (old models load as `"bins"`).
* **Inference**: `Predictor.uses_forecast`; `predict_last` fills `SymbolPrediction.touch` (bins,) and `.occ`
  (bins+2,). `explain-map` adds the panel "Where price can go in the next H bars" (predicted vs climatological touch,
  predicted occupancy, and the realized range/occupancy when t is at least H bars before the end of the data).

### 5.6 Strategy (`propformer/strategy/`)

**signals.py**
- `cost_r(entry_price, stop_distance, costs) -> float` — conservative round trip in R:
  `((taker+slippage) + (taker+slippage+stop_slippage)) · entry_price / stop_distance`.
- `expected_value(p, r_hat, tp_r, cost, source) -> float`: cls = `p[TP]·tp_r − p[SL]·1 − cost`
  (timeout ≈ 0 R); reg = `r_hat − cost`; blend = mean of both.
- `generate_intents(ts, bars: dict[str, SymbolBar], preds: dict[str, SymbolPrediction], cfg, relaxed=False) -> list[TradeIntent]`:
  per symbol with a prediction, finite ATR > 0 and price > 0 (and in `firm.allowed_symbols` if
  set): stop_distance = sl_atr_mult·ATR, tp_distance = tp_atr_mult·ATR; EV for allowed sides;
  keep the better side; filter `ev ≥ min_ev_r and p_tp ≥ min_p_tp` unless `relaxed`; sort by EV desc.

**sizing.py** — `PropRiskSizer(cfg).size(intent, equity, rules, guard, positions, prices, post_target=False) -> (qty, risk_amount)`.
Money in quote currency; `I = rules.initial_balance`.
1. risk % = `micro_risk_pct` if post_target, else `funded_risk_pct` (mode funded) or `base_risk_pct`.
2. Drawdown scaling (not for micro): `headroom = equity − internal_max_floor`,
   `full = max_loss_buffer · rules.max_loss_amount()`,
   `scale = clip((headroom/full)^gamma, min_risk_scale, 1)`; headroom ≤ 0 → no trade.
3. `risk = I · pct/100 · scale`.
4. Target glide (challenge, target exists, not micro): `need = target·(1+cushion/100) − equity`;
   if need > 0: `risk = min(risk, 1.25·need/tp_R)`.
5. Caps: `risk ≤ I·max_risk_pct/100`; firm cap `risk ≤ I·firm.max_risk_per_trade_pct/100 / slippage_buffer_mult`.
6. Open-risk cap: `Σ open risk_amount + risk ≤ I·max_open_risk_pct/100`.
7. Budget: worst case of the new trade `wc = risk·(slippage_buffer_mult + 2·taker·entry/stop_distance)`
   must be ≤ `0.95·guard.room(...)`; otherwise scale risk down to fit (≤ 0 → no trade).
8. `qty = risk/stop_distance`; leverage cap: `Σ open notional + qty·entry ≤ equity·min(risk.max_leverage, firm.max_leverage or ∞)`.
9. Notional < `min_notional` → (0, 0). Return `(qty, qty·stop_distance)`.

**engine.py** — `DecisionEngine(cfg)` owns `guard: RiskGuard`, `sizer: PropRiskSizer`,
per-symbol cooldowns, and the set of firm-days with a micro trade.
`on_bar(ts, bars, preds, balance, equity, positions, rules) -> list[Action]` (`ts` = bar close;
the executor has already called `rules.update`). Order:
1. `rules.status` PASSED/FAILED → `[CloseAllAction, HaltAction(until=None)]` (once; then `[]`).
2. `guard.check(ts, equity, rules)` → return its actions if any.
3. Halted (`guard.is_halted(ts)`) → `[CloseAllAction("halted")]` if positions else `[]`.
4. If `firm.weekend_holding_allowed` is False: from Fri 20:00 UTC to Sun 22:00 UTC close all, no entries.
5. Target (challenge): `equity ≥ target·(1+cushion/100)` and positions → `[CloseAllAction("target")]`.
   `post_target = balance ≥ target` (min days not yet met, otherwise rules would be PASSED);
   with `post_target_mode == "stop"` → no entries.
6. Exits: `bars_held ≥ horizon_bars` → `CloseAction("time")`; `exit_on_flip` and opposite EV ≥
   `flip_ev_r` → `CloseAction("flip")`.
7. Entries: `generate_intents(relaxed=post_target)`; skip symbols held/closing/cooling-down;
   respect `max_positions` (and firm `max_open_positions`), `max_same_direction`,
   `max_new_trades_per_bar`; post-target micro: ≤ 1 trade per firm-day, top intent only, tag
   "micro". Size each with the sizer, counting already-emitted opens as virtual positions.
   `OpenAction(stop_price = entry − sign·stop_distance, tp_price = entry + sign·tp_distance, …)`.
8. Return closes first, then opens.
Also: `on_position_opened(pos, ts)`, `on_trade_closed(trade)` (SL exit → cooldown
`cooldown_bars` bars), `state_dict()` / `load_state_dict()` (includes guard state).

### 5.7 Risk (`propformer/risk/`)

**rules.py** — `RuleTracker(firm, phase, initial_balance, start_ts)`; JSON-safe `to_dict()` /
`from_dict(firm, phase, d)`.
- State: status, fail_reason, initial, start_ts, day_key, day_start_balance, day_start_equity,
  hwm (init = initial), last_balance, last_equity, trading_days (set of day keys), passed_at,
  failed_at, last_ts.
- `update(ts, balance, equity, equity_low=None, equity_high=None) -> PhaseStatus`:
  1. Not ACTIVE → return status.
  2. Firm-day rollover (key changed): `day_start_balance/equity = last_balance/last_equity`
     (state at the reset instant); trailing_eod: `hwm = max(hwm, last_equity)`.
  3. trailing_intraday: `hwm = max(hwm, equity_high or equity)`.
  4. `low = equity_low or equity`; `low ≤ daily_floor()` → FAILED "daily_loss";
     `low ≤ max_floor()` → FAILED "max_loss".
  5. `max_calendar_days` exceeded → FAILED "time_limit".
  6. target set, `min(balance, equity) ≥ target_equity()` and `days_traded ≥ min_trading_days` → PASSED.
  7. Store last_balance/last_equity/last_ts.
- `record_trade_open(ts)`; `day_reference()` (balance | equity | max of both at day start);
  `daily_floor() = ref − pct/100·(initial if basis=="initial" else ref)`;
  `max_loss_amount()` (initial·pct/100; peak basis: hwm·pct/100);
  `max_floor()`: static `initial − amount`; trailing `hwm − amount` (peak basis `hwm·(1−pct/100)`),
  capped at `initial` when `trailing_lock_at_initial`; `floor()`; `target_equity()`;
  `days_traded`; `calendar_days(ts)`; properties `status`, `fail_reason`, `initial_balance`.

**guard.py** — `RiskGuard(cfg)`; `state_dict()`/`load_state_dict()`.
- `internal_floors(rules) -> (daily, max_)`:
  `daily = ref − daily_loss_buffer·(ref − rules.daily_floor())`;
  `max_ = rules.max_floor() + (1 − max_loss_buffer)·rules.max_loss_amount()`.
- `effective_floor(rules)`; `open_worst_case(positions, prices)` = Σ `Position.worst_case_loss(mark, slippage_buffer_mult, taker_fee)`;
  `room(rules, equity, positions, prices) = equity − effective_floor − open_worst_case`.
- `check(ts, equity, rules) -> list[Action]` (each bar in backtest, every guard tick live), first hit wins:
  rules FAILED → close all + permanent halt; `equity ≤ internal max` → close all + permanent
  halt ("guard_max"); `equity ≤ internal daily` → close all + halt until `next_reset`
  ("guard_daily"); soft daily stop (`equity ≤ ref·(1−soft/100)`) → same until reset; daily
  profit cap (`risk.daily_profit_cap_pct`, or derived from `firm.consistency_max_day_share`·target·0.9)
  → same until reset. Idempotent: no repeated actions while already halted for that reason.
- `is_halted(ts)`, `halt(reason, until)`, `clear_halt()`.

### 5.8 Backtest (`propformer/backtest/`)

**engine.py** — `Backtester(cfg, panel, preds, phase=None, mode=None, stop_on_pass=True, stop_on_fail=True)`;
`run(start=None, end=None, initial_balance=None) -> BacktestResult`. ATR via
`features.engineering.compute_atr`. Predictions aligned with `preds.align_to(panel.index)`.
Per bar t (`ts_open = index[t]`, `ts_close = ts_open + Δ`):
1. Funding at `ts_open` for open positions: `pay = sign·qty·open[t]·funding[t,a]` (long pays positive rates).
2. Execute pending actions from the previous decision at `open[t]`: closes at
   `open·(1 ∓ slippage)` + taker fee; opens fill at `open·(1 ± slippage)`, stop/TP placed at
   **fill ∓/± distance**, taker entry fee, `rules.record_trade_open`, `engine.on_position_opened`.
3. Intrabar per position: gap at open beyond stop/TP (positions opened earlier) → exit at open;
   then SL first (`stop·(1∓(slippage+stop_slippage))`, taker) else TP (maker & no slippage if
   `tp_is_maker`, else taker with slippage). Record `Trade`, call `engine.on_trade_closed`.
4. Equity at close plus `equity_low`/`equity_high` from bar extremes of remaining positions.
5. `rules.update(ts_close, balance, equity, equity_low, equity_high)`; FAILED & stop_on_fail →
   close out at close, stop.
6. `bars_held += 1`; build `bars`/`preds` for t; `actions = engine.on_bar(ts_close, ...)` → pending.
7. PASSED & stop_on_pass → close out, stop. End of range → close at last close ("end").
`BacktestResult`: equity DataFrame (index bar close; balance, equity, equity_low, equity_high,
n_pos, floor_daily, floor_max), trades, status, fail_reason, passed_at, start, end,
initial_balance, days_traded, rules_state; `trades_df()`, `summary()`.

**challenge.py** — `simulate_challenges(cfg, panel, preds, start_every_days=None, max_days=None, include_funded=True) -> ChallengeReport`:
OOS range = timestamps with any prediction. Attempts start every N days; each runs the firm's
phases sequentially (fresh `account_size`, phase k+1 starts at the firm-day after phase k
passes), capped at `max_calendar_days` or `challenge_max_days`. Outcomes: passed / failed
(reason) / timeout / censored (data ended; excluded from pass-rate denominators). If all
phases pass and `include_funded`: funded stage for `funded_eval_days` (mode funded, no target)
→ return % and breach. Summary: attempts, per-phase and overall pass rates, median days,
fail-reason counts, funded survival & mean return. `ChallengeReport.to_json(path)`.

**montecarlo.py** — `daily_r_sequences(result, firm) -> list[list[float]]` (R multiples grouped
by firm-day, empty days included); `simulate_risk_grid(daily_r, cfg, risk_grid=None, n_runs=None, seed=None) -> pd.DataFrame`
(block bootstrap of days, sizing with DD scaling + glide, phase-1 rules applied after every
trade; columns risk_pct, pass_prob, fail_daily, fail_max, timeout, median_days); vectorised
over runs; `recommend_risk(table) -> float` (max pass_prob, ties → lower risk).

**report.py** — `summarize(result) -> dict` (total return %, max DD %, worst/best day %,
daily Sharpe (√365), trades, win rate, profit factor, avg R, fees, funding, exposure,
per-symbol stats, monthly returns); `write_backtest_report(result, out_dir, title)` →
summary.json, trades.csv, equity.csv, equity.png, report.md;
`write_challenge_report(report, mc_table, eval_summary, out_dir)` → **challenge_summary.json**
(keys: `oos_n_trades`, `oos_profit_factor`, `oos_avg_r`, `pass_rate_all`, `pass_rate_phase`,
`recommended_risk_pct`, `generated_at`, `model_trained_until`), attempts.csv, mc_risk.csv,
challenge.md, png charts.

The continuous **evaluation backtest** (`propformer backtest`) runs mode "challenge" with an
eval phase without target and with 100 % loss limits (strategy + guard behaviour only, no
firm stop-outs). Its trades feed the Monte-Carlo sweep.

### 5.9 Execution (`propformer/execution/`)

**broker.py** — dataclasses `BrokerPosition(symbol, side, qty, entry_price, mark_price, unrealized_pnl, stop_price, tp_price)`,
`OrderResult(ok, symbol, side, qty, avg_price, order_id, protected, fee=0.0, message="")`;
ABC `Broker`: `balance_equity()`, `positions()`, `last_prices(symbols)`,
`open_position(symbol, side, qty, stop_distance, tp_distance)` (market entry, then reduce-only
stop and TP relative to the fill; **if the stop cannot be confirmed after 3 attempts, market-close
immediately and return ok=False**), `close_position(symbol)`, `close_all()`,
`ensure_protection(symbol, side, qty, stop_price, tp_price) -> bool`, `normalize_qty(symbol, qty)`
(round down to step; 0 below min), `setup(symbols, leverage, margin_mode)`, `sync()`
(paper: process triggers), `realized_exit(symbol, since) -> (price, fee) | None`.

**ccxt_broker.py** — `CcxtBroker(cfg)`: keys from env (`python-dotenv`), `make_exchange`.
Entry `create_order(market)` with attached `stopLoss`/`takeProfit` params where supported;
verify via `fetch_positions`/`fetch_open_orders`; fallback separate orders with
`params={"stopLossPrice": p, "reduceOnly": True}` / `{"takeProfitPrice": p, "reduceOnly": True}`.
Retries with backoff on `NetworkError`/`RateLimitExceeded` only. balance = wallet total in
quote; equity = balance + Σ unrealised PnL. Tested with a fake exchange object.

**paper_broker.py** — `PaperBroker(costs, initial_balance, price_fn, state_path=None, funding_fn=None)`:
fills at last ± slippage, taker fees, SL/TP triggered in `sync()` from polled prices, optional
funding at 00/08/16 UTC, JSON persistence. Signals-only mode = PaperBroker + notifications of
every order with exact size/stop/TP for manual execution on platforms without an API.

**state.py** — `StateStore(path).load()/save(d)` (atomic); `TradeLog(csv).append(trade)`.

**notify.py** — `Notifier(exec_cfg).send(text, level="info")`: log + optional webhook
(`{"content": text}`) + optional Telegram; never raises; de-duplicates bursts.

**live.py** — `LiveTrader(cfg, broker, predictor, feed, notifier, store, trade_log, clock=utc_now)`;
`run_forever()` and testable `step(now)`. Each guard tick: `broker.sync()`; balance/equity/positions;
reconcile book (positions gone on exchange → Trade via `realized_exit` or last price → engine
& log & notify; unknown positions → adopt + warn); `rules.update`; `engine.guard.check` →
execute; every ~60 s `ensure_protection`. After each bar close + `bar_delay_sec`: `feed()` →
ATR + `predictor.predict_last` → `engine.on_bar` → closes then opens. Persist rules, engine,
book and last bar after every change. PASSED/FAILED → flatten, notify, stop trading.
Refuses to start if `cfg.labels` differs from the model's training label config.

### 5.10 CLI (`propformer/cli.py`)

`propformer [--config PATH] [--firm PATH] [--set key=value ...] [-v] <command>`:
`init-config`, `download`, `train` (`--wf-only` / `--final-only`), `backtest`, `challenge`
(eval backtest + rolling challenges + MC sweep + reports), `paper [--signals-only]`,
`live [--i-accept-the-risk] [--force]` (go-live gate: `challenge_summary.json` must meet
`gate_min_trades`, `gate_min_profit_factor`, `gate_min_pass_rate` unless `--force`), `status`,
`demo` (synthetic end-to-end in a temp dir with a tiny model).

## 6. Required tests (minimum)

- rules: each daily basis/reference, static/trailing/EOD, lock at initial, pass needs min days,
  time limit, timezone rollover, to_dict round-trip.
- guard/sizing: randomized property test — after any admitted entry, equity with all stops
  hit at `slippage_buffer_mult` stays above the firm floor; glide; caps; micro mode; leverage.
- engine: PASSED/FAILED handling, halts, time exit, flip, cooldown, max positions, closes before opens.
- features: causality (truncated panel ⇒ identical values), no NaN, shapes.
- labels: hand-built paths (TP, SL, same-bar tie ⇒ SL, gap, timeout, end invalid).
- dataset/splits: no overlap, purge gap honoured, window shapes/masks.
- model: forward shapes, masking, tiny-batch overfit, predictor save/load round-trip.
- backtest: deterministic scenario with exact PnL/fees/funding, breach detection, stop on pass.
- challenge/MC: run on small synthetic data; probabilities in [0, 1].
- execution: PaperBroker fills & triggers; LiveTrader.step with fakes; CcxtBroker with a fake exchange.
- e2e (slow): synthetic data → walk-forward → backtest → challenge → reports.
