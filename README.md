# PropFormer

A local, prop-firm-rule-aware trading system for crypto perpetual futures. It runs on your own
desktop (Windows, macOS or Linux). A multi-asset transformer predicts how the exact
stop-loss / take-profit trade the bot will place is going to end, and a risk layer keeps every
decision inside your prop firm's daily-loss and max-loss rules.

Architecture and module specification: [`docs/DESIGN.md`](docs/DESIGN.md).

> **Honest expectations - read this first**
>
> - **There is no guarantee.** No software can promise to pass a prop-firm challenge or to make money.
>   Markets change, and a model that looked good in a test can stop working.
> - **Most attempts fail.** Most people who buy a challenge fail it, with or without a bot. Treat the
>   challenge fee as money you can afford to lose.
> - **The go-live gate is a minimum, not a promise.** `propformer live` refuses to start unless your own
>   out-of-sample report meets minimum thresholds (trades, profit factor, challenge pass rate). Passing
>   it means "not obviously broken", nothing more.
> - **Paper-trade first**, for weeks, then run on an exchange testnet/demo account, and only then risk money.
> - **Check your firm's terms.** Many firms restrict or ban bots, API trading, copy trading across accounts,
>   high-frequency activity or particular strategies. Breaking the terms can void payouts. Read them.
> - The rule presets in `configs/firms/` are **examples**. Enter your firm's current rules yourself.

---

## 1. How it works

1. **Data.** 4-hour candles (configurable; 4h beat 1h out of sample, see `docs/RESULTS.md`) and funding rates for a list of perpetual contracts, downloaded
   from Binance's public bulk archive (no key needed) or via ccxt.
2. **Features.** Scale-free features (returns, ATR-normalised ranges, volume, volatility regime, time of day...).
3. **Labels that match the executed trade.** For each bar and for both directions we simulate the *exact* bracket
   the bot will place: entry at the next open, stop at `sl_atr_mult` x ATR, take-profit at `tp_atr_mult` x ATR,
   time exit after `horizon_bars`. The label is which barrier is hit first (take-profit, stop, or time); fees,
   slippage and funding are subtracted afterwards when the strategy computes each trade's expected value. The model therefore learns the outcome of the trade you will really take, not a vague
   "price goes up" target.
4. **Model.** A patch-based transformer: a temporal transformer per symbol, then a cross-asset transformer that
   lets symbols see each other. It outputs, per symbol and side, class probabilities (TP / SL / timeout) and an
   expected-R regression. A `linear` baseline model is available so you can check the transformer beats something simple.
5. **Walk-forward training.** `propformer train` trains on expanding windows and predicts only data the model
   has never seen. Those out-of-sample predictions feed the backtest and challenge simulation, so reported
   numbers are not in-sample. A final model is then trained on all data for live use.
6. **One shared decision core.** Backtest, paper trading and live trading all call the same
   strategy engine and risk guard. What you backtest is the code that trades.
7. **Risk layer.** Sizes each trade so the *worst case* (stop slippage included) cannot breach your firm's
   limits, with internal buffers inside the firm's rules (section 7).

## 2. Install

Requires Python 3.10+ (3.11-3.13 tested). Use a virtual environment.

**Linux / macOS**
```bash
git clone <this repo> propformer && cd propformer
python3 -m venv .venv && source .venv/bin/activate
```

**Windows (PowerShell)**
```powershell
git clone <this repo> propformer; cd propformer
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1      # if blocked: Set-ExecutionPolicy -Scope Process RemoteSigned
```

Then install **torch first** (pick one), then the project:

```bash
# CPU only (works everywhere; fine for the demo and modest training)
pip install torch --index-url https://download.pytorch.org/whl/cpu
# NVIDIA GPU (Windows/Linux): use the command for your CUDA version from https://pytorch.org/get-started/locally/
#   e.g.  pip install torch --index-url https://download.pytorch.org/whl/cu124
# Apple Silicon (macOS): the default wheel already supports MPS
#   pip install torch

pip install -e .            # add  .[dev]  to run the tests
propformer --help           # check the console script works
```

`train.device: auto` picks CUDA, then Apple MPS, then CPU. Force one with `--set train.device=cpu|cuda|mps`.
Training is the only heavy step. Live trading needs no GPU (one forward pass per bar).

## 3. Five-minute demo

```bash
propformer demo                      # temp directory, synthetic data
propformer demo --dir demo_out       # keep the results
```

It generates synthetic prices with a planted, learnable signal, runs walk-forward training, trains a final model,
backtests it and runs the challenge simulation (about 2 minutes on 4 CPU cores). You will see lines like
`[3/4] backtest:` and `[4/4] challenge simulation:` with return, drawdown, trades, profit factor and pass rate.
This **only proves the pipeline works**. On synthetic data with a planted signal the numbers look great and mean
nothing about real markets.

## 4. The full workflow

```bash
propformer init-config -o my.yaml          # 1. write a fully expanded config (edit it)
#  2. edit my.yaml: firm rules (section 5), symbols, costs, execution.exchange / account_name
propformer --config my.yaml download       # 3. fetch history into data/
propformer --config my.yaml train          # 4. walk-forward + final model  -> artifacts/
propformer --config my.yaml backtest       # 5. continuous out-of-sample backtest
propformer --config my.yaml challenge      # 6. rolling challenge attempts + Monte-Carlo risk sweep
propformer --config my.yaml paper          # 7. paper trade on live prices (no orders sent)
propformer --config my.yaml live --i-accept-the-risk   # 8. real orders (gate must pass)
```

Global flags go **before** the command: `--config PATH`, `--firm PATH` (firm-rules preset that overrides the config's),
`--set KEY=VALUE` (repeatable, e.g. `--set risk.base_risk_pct=0.4`), `-v`.
`train` also takes `--wf-only` / `--final-only`. `paper` takes `--signals-only`. `live` takes `--force` (bypass the gate; not recommended).

Where things land (defaults):

| What | Path |
|---|---|
| Downloaded candles | `data/` |
| Walk-forward predictions, report | `artifacts/oos_predictions.npz`, `artifacts/wf_report.json` |
| Final model (+ `meta.json`) | `artifacts/model/` |
| Backtest report | `artifacts/reports/backtest/` (`report.md`, `summary.json`, `trades.csv`, `equity.csv`, `equity.png`) |
| Challenge report | `artifacts/reports/` (`challenge_summary.json`, `challenge.md`, `challenge.png`, `attempts.csv`, `mc_risk.csv`) |
| Trader state, trade log | `state/<account>_<mode>.json`, `state/<account>_<mode>_trades.csv` |
| Logs | `logs/` |

`train` on 10 symbols and ~6 years of 4h data with a 3-model ensemble takes roughly 10-40 minutes on a 4-core CPU
(much less on a GPU); 1h data is ~4x slower. Use
`--set train.sample_stride=4` for a quicker first run. If you raise `n_seeds` (ensemble), run the walk-forward with the same value: averaging members makes probabilities less extreme, so thresholds must be re-checked.

## 5. Entering your firm's rules

Rules live under `firm:` in the config, or in a separate preset file passed with `--firm` (or `firm_preset:`
in the config). Three examples are in `configs/firms/`:

| Preset | Describes |
|---|---|
| `two_step_10_5.yaml` | Classic two-step: 10 % then 5 % target, 5 % daily loss of the initial balance measured from the daily-reset balance, 10 % static max loss. |
| `one_step_trailing.yaml` | One step, 10 % target, 4 % daily loss from the higher of balance/equity at the reset, 6 % **trailing** intraday max loss that locks at the initial balance. |
| `two_step_equity_daily.yaml` | Two step typical of crypto-perp firms: 5 % daily loss from the higher of balance/equity at the reset (floating PnL counts), static 10 % max loss, mandatory stop loss and a cap on risk per trade. |

Always compare with your firm's *current* rulebook; wording like "balance-based" or "equity-based" matters a lot.
All `*_pct` values are percent (`5.0` = 5 %).

**`firm:` (FirmRules)**

| Field | Meaning |
|---|---|
| `name` | Label shown in reports. |
| `account_size` | Starting balance in quote currency (USDT/USD). Percent rules are relative to this. |
| `timezone` | Timezone of the firm's daily reset (IANA name, e.g. `UTC`, `Europe/Prague`). |
| `reset_hour` | Local hour (0-23) at which the firm's trading day rolls over. |
| `phases` | List of challenge phases, in order (see PhaseRules below). One entry for one-step, two for two-step. |
| `funded` | Rules after the challenge (usually `profit_target_pct: null`). |
| `max_leverage` | Firm cap on gross notional / equity. `null` = none. |
| `max_risk_per_trade_pct` | Firm cap on loss-at-stop per trade (% of initial). `null` = none. |
| `stop_loss_required` | Firm requires a stop on every position (the bot always sets one). |
| `allowed_symbols` | Whitelist of tradable symbols. `null` = any. |
| `max_open_positions` | Firm cap on simultaneous positions. `null` = none. |
| `hedging_allowed` | Whether long and short on one symbol is allowed. |
| `weekend_holding_allowed` | If `false`, the bot flattens before the weekend. |
| `min_trade_duration_sec` | Minimum holding time some firms require. `null` = none. |
| `consistency_max_day_share` | "Consistency rule": no single day may exceed this share of total profit (e.g. `0.4`). The bot caps daily profit accordingly. |
| `notes` | Free text. |

**Each phase (PhaseRules)**

| Field | Meaning |
|---|---|
| `name` | Phase label. |
| `profit_target_pct` | Profit needed to pass, % of initial. `null` = no target (funded). |
| `daily_loss_pct` | Daily loss allowance, % (basis chosen by `daily_loss_basis`). |
| `daily_loss_basis` | `initial`: allowance = pct x initial balance. `day_start`: pct x the day's reference value. |
| `daily_loss_reference` | What the daily floor counts down from: `balance` or `equity` at the daily reset, or `max_balance_equity` (the higher of the two). |
| `max_loss_pct` | Max total loss allowance, %. |
| `max_loss_type` | `static`: floor fixed below the initial balance. `trailing_intraday`: floor trails the equity high-water mark live. `trailing_eod`: trails the end-of-day high-water mark. |
| `max_loss_basis` | For trailing types: `initial` (distance = pct of initial) or `peak` (distance = pct of the high-water mark). |
| `trailing_lock_at_initial` | If true, a trailing floor never rises above the initial balance (common "locks at breakeven" rule). |
| `min_trading_days` | Minimum days with at least one trade before the phase can pass. |
| `max_calendar_days` | Time limit; `null` = unlimited. |

Select the phase you are currently in with `risk.phase_index` (0 = first phase) and, after passing everything,
`risk.mode: funded`. Set `costs.taker_fee`, `maker_fee` and `slippage` to your real account's values. The CLI prints
`WARNING:` lines for configurations that look inconsistent.

## 6. Backtest, challenge and reading the reports

`propformer backtest` runs one continuous out-of-sample backtest (the model only ever trades data it did not train on).
`propformer challenge` starts simulated challenge attempts every `backtest.challenge_start_every_days` days, each
played with your exact firm rules, and then runs a Monte-Carlo sweep over risk-per-trade values.

`artifacts/reports/challenge_summary.json`:

| Key | Meaning |
|---|---|
| `oos_n_trades`, `oos_profit_factor`, `oos_avg_r` | Out-of-sample trade count, gross profit / gross loss, and mean R per trade. `oos_avg_r` near 0 or negative means no edge after costs. |
| `oos_total_return_pct`, `oos_max_drawdown_pct` | Return and worst drawdown of the continuous backtest. |
| `pass_rate_all`, `pass_rate_phase` | Share of rolling simulated attempts that passed all phases, and per phase. |
| `n_attempts`, `n_censored` | Attempts started, and those cut off by the end of data (unfinished). |
| `median_days_to_pass` | Typical time to the target. |
| `fail_reasons` | Counts of `daily_loss`, `max_loss`, `time_limit`. |
| `funded` | Survival of simulated funded periods. |
| `recommended_risk_pct` | Per-trade risk with the best Monte-Carlo pass probability that keeps breach probability low. |
| `model_trained_until`, `generated_at`, `firm` | Provenance. |

`mc_risk.csv` (also in `challenge.md`) re-samples the trade history in blocks of days (`backtest.mc_block_days`)
for each risk level in `backtest.mc_risk_grid`:

| Column | Meaning |
|---|---|
| `risk_pct` | Per-trade risk tested. |
| `pass_prob` | Probability of reaching the target. |
| `fail_daily`, `fail_max` | Probability of breaching the daily / max loss. |
| `timeout` | Probability of running out of time. |
| `median_days` | Median days to resolve. |

Look for the risk level where `pass_prob` is high while `fail_daily + fail_max` stays small, and treat the figures
as optimistic: they assume the future looks like the out-of-sample past. Always compare the transformer against
`--set model.kind=linear`.

**Go-live gate** (`execution.gate_*`): `live` requires `oos_n_trades >= 100`, `oos_profit_factor >= 1.10`
and `pass_rate_all >= 0.40` in `challenge_summary.json`. Raise them if you like.

## 7. How the risk layer works

All values are in `risk:` and are deliberately stricter than the firm's rules.

| Mechanism | Default | Why |
|---|---|---|
| Internal buffers `daily_loss_buffer`, `max_loss_buffer` | 0.6 / 0.75 | Only 60 % of the daily allowance and 75 % of the max-loss allowance is ever usable. Gaps, slippage and latency eat the remainder. Breaching the **internal** floor closes everything and halts; the firm's floor is not touched. |
| Worst-case budget | `slippage_buffer_mult: 1.5` | Every open position is assumed to lose 1.5x its planned loss plus fees. A new trade is sized only if equity minus that total worst case stays above the internal floor. |
| Per-trade risk | `base_risk_pct: 0.5` (challenge), `funded_risk_pct: 0.25`, cap `max_risk_pct: 1.0` | % of the initial balance risked at the stop. |
| Open-risk and position caps | `max_open_risk_pct: 2.0`, `max_positions: 4`, `max_same_direction: 3`, `max_leverage: 5` | Limits correlated pile-ups. |
| Soft daily stop | `soft_daily_stop_pct: 2.0` | After a 2 % loss on the day, close all and halt until the firm's next reset. Cheap insurance far inside the firm limit. |
| Daily profit cap | `daily_profit_cap_pct: null` | Optional. Also derived automatically from `consistency_max_day_share`. |
| Drawdown scaling | `dd_scaling_gamma: 1.0`, `min_risk_scale: 0.25` | Risk shrinks in proportion to the remaining room above the internal max-loss floor (never below 25 % of normal). |
| Target glide | `target_glide: true`, `target_cushion_pct: 0.1` | Near the profit target, risk only what one winning trade needs (with 25 % margin), so you do not gamble past the finish. |
| Post-target micro trades | `post_target_mode: micro`, `micro_risk_pct: 0.05` | Once the target is reached but `min_trading_days` is not, keep making tiny trades to satisfy the day count (`stop` = just stand down). |
| Halts | | Temporary halts (daily) lift at the firm's next reset. A permanent halt (internal max-loss) stays until you act. |

**Clearing a halt.** Stop the running process, inspect with `propformer status`, then:
```bash
propformer --config my.yaml status --clear-halt        # asks for confirmation; add --yes to skip
```
Only do this when you understand why it halted. If the phase itself has ended (passed or failed), use
`status --reset-account` instead (section 10) and start the next phase/account.

## 8. Exchange and API setup

1. Create the exchange API key on the exchange your prop account actually trades on (set `execution.exchange`
   to its ccxt id, e.g. `bybit`, `okx`, `bitget`, `binance`). Permissions: **read + trade only. Withdrawals OFF.**
   Restrict by IP if the exchange allows. PropFormer never needs withdraw/transfer permission.
2. Copy `.env.example` to `.env` (it is git-ignored; never commit it) and fill in the key variables. The variable
   *names* are set by `execution.api_key_env`, `api_secret_env`, `api_password_env` (OKX/Bitget passphrase).
   Telegram alerts: `PF_TELEGRAM_TOKEN`, `PF_TELEGRAM_CHAT_ID`. A Discord/Slack-compatible `execution.webhook_url` also works.
3. Test on the exchange's **testnet/demo** first: `--set execution.testnet=true` (use testnet keys).
4. Set `execution.leverage` and `margin_mode` (margin only; risk comes from sizing, not leverage).

**One process per account.** Each prop account gets its own config (or `--set` overrides) with a unique
`execution.account_name`, and its own key variables:
```bash
propformer --config acct_a.yaml live --i-accept-the-risk
propformer --config acct_b.yaml live --i-accept-the-risk
```
State is kept per account in `state/<account_name>_<mode>.json` (rule tracker, positions, halts, last bar) plus
`..._trades.csv` and, for paper, `..._broker.json`. Never run two processes on the same account.

## 9. Mandatory testnet/demo checklist before real money

Run `propformer ... paper` first, then `live` against testnet/demo, and confirm **all** of the following:

- [ ] After an entry, a **stop-loss is attached** on the exchange (check the order list, not just the log).
- [ ] The position, stop and take-profit are **visible in the exchange's web UI** with the quantities the bot logged.
- [ ] `propformer status` **balance and equity match** the exchange / prop dashboard (within fees and funding).
- [ ] The firm floors and internal floors printed by `status` match the numbers on your firm's dashboard.
- [ ] A **manual stop-out is reconciled**: cancel/trigger a stop by hand on the exchange; within a bar or two the bot
      notices, books the trade in `state/..._trades.csv` and does not reopen a phantom position.
- [ ] **Restart safety**: kill the process with a position open, restart it, and see it resume the same state without duplicating orders.
- [ ] A forced guard breach (e.g. lower `risk.soft_daily_stop_pct` temporarily) flattens everything and `status` shows the halt; `--clear-halt` works.
- [ ] Notifications reach you (Telegram/webhook).
- [ ] The go-live gate passed on a model trained on recent data, and you paper-traded for a meaningful period.

Skipping any of these is how accounts get lost.

## 10. Operator commands

```bash
propformer --config my.yaml status
```
shows, per mode (`live`, `paper`, `signals`): phase status, balance and equity, trading days, high-water mark,
**firm floors** and **internal floors**, **room** (equity above the internal floor after worst-case open risk;
open positions are marked at entry price), halt state, open positions, closed-trade stats, the model, and the go-live gate.

| Command | Effect |
|---|---|
| `status --clear-halt` | Clears a guard halt in the saved state after a `yes` confirmation (`--yes` skips the prompt). Restart the trader afterwards. |
| `status --reset-account` | Archives the state files as `*.<timestamp>.bak` after confirmation (`--yes` skips) so a new phase or a new account starts fresh. Nothing is deleted. |

## 11. Signals-only mode (no API)

For prop platforms without an API (e.g. a proprietary terminal) run:
```bash
propformer --config my.yaml paper --signals-only
```
It runs a paper account and sends notifications (log, Telegram/webhook) with the exact symbol, side, size, stop and
take-profit for you to enter by hand, and the exit signals. Keep the paper balance equal to your real account
(`execution.paper_initial_balance`) and execute promptly: manual fills differ from the model's assumptions.

## 12. Running unattended

The machine must stay on, awake and online. Disable sleep (Windows: Power options; macOS: `caffeinate -s` or
Energy settings; Linux: `systemctl mask sleep.target`). Restarts are safe: state is persisted atomically and
the trader reconciles with the exchange on start. Use a UPS/VPS if you can.

**Windows Task Scheduler** (at logon, restart on failure):
```powershell
$a = New-ScheduledTaskAction -Execute "C:\propformer\.venv\Scripts\propformer.exe" `
  -Argument "--config C:\propformer\acct_a.yaml live --i-accept-the-risk" -WorkingDirectory "C:\propformer"
$t = New-ScheduledTaskTrigger -AtLogOn
$s = New-ScheduledTaskSettingsSet -RestartCount 99 -RestartInterval (New-TimeSpan -Minutes 1) -StartWhenAvailable
Register-ScheduledTask -TaskName "PropFormer acct_a" -Action $a -Trigger $t -Settings $s
```

**macOS launchd** (`~/Library/LaunchAgents/com.propformer.acct_a.plist`, then `launchctl load` it):
```xml
<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0"><dict>
  <key>Label</key><string>com.propformer.acct_a</string>
  <key>ProgramArguments</key><array>
    <string>/Users/me/propformer/.venv/bin/propformer</string>
    <string>--config</string><string>/Users/me/propformer/acct_a.yaml</string>
    <string>live</string><string>--i-accept-the-risk</string>
  </array>
  <key>WorkingDirectory</key><string>/Users/me/propformer</string>
  <key>RunAtLoad</key><true/><key>KeepAlive</key><true/>
  <key>StandardOutPath</key><string>/Users/me/propformer/logs/launchd.out</string>
  <key>StandardErrorPath</key><string>/Users/me/propformer/logs/launchd.err</string>
</dict></plist>
```

**Linux systemd** (`/etc/systemd/system/propformer-acct_a.service`, then `systemctl enable --now propformer-acct_a`):
```ini
[Unit]
Description=PropFormer acct_a
After=network-online.target
Wants=network-online.target

[Service]
WorkingDirectory=/home/me/propformer
ExecStart=/home/me/propformer/.venv/bin/propformer --config acct_a.yaml live --i-accept-the-risk
Restart=on-failure
RestartSec=15

[Install]
WantedBy=multi-user.target
```

A trader that stopped because the phase ended or failed (`STOPPED` in `status`) will refuse to restart until you run `status --reset-account`. This is on purpose.

## 13. Retraining

Markets drift. Re-run `download` and `train` periodically (e.g. monthly), re-run `challenge`, check the gate, and
restart the trader. Keep an eye on `model_trained_until` in `challenge_summary.json`.

## 14. Troubleshooting and FAQ

- **`no trained model in artifacts/model`**: run `propformer train` (the `--config` must match the one you trained with).
- **`go-live gate NOT passed`**: the report is missing or below thresholds. Improve the model/data, or paper trade more. `--force` exists but you are on your own.
- **`cfg.labels differs from the model's training label config`**: you changed `labels:` after training. Retrain, or revert.
- **Timezone errors on Windows**: install `tzdata` (a declared dependency; `pip install -e .` includes it) and use IANA names.
- **Training is slow**: use a GPU, `--set train.sample_stride=4`, fewer symbols/epochs, or `train.threads=N`. Keep `train.num_workers: 0` on Windows.
- **`ccxt` errors / rate limits**: the broker retries transient errors; exchange rejections are not retried. Check the log in `logs/`.
- **Download fails**: the Binance archive may be blocked in your country; try `data.source: ccxt` with `data.ccxt_exchange`.
- **The bot stopped trading**: `propformer status`. Look for HALTED (daily halts lift at the firm's reset; permanent ones need `--clear-halt`), STOPPED, or a failing gate.
- **Does it trade while I sleep?** Yes, 24/7, until stopped. Is that allowed by your firm? Check.
- **Can I run several accounts?** Yes, one process and one `account_name` each (section 8). Check your firm's rules on copy trading first.
- **Do the backtest numbers predict live results?** No. They are out-of-sample estimates that ignore regime changes and execution surprises.
- **Is my API key safe?** Keys are read from the environment / `.env`, never written to state or logs. Use trade-only keys.

## 15. Tests

```bash
pip install -e .[dev]
pytest -q            # fast tests only (under a minute)
pytest -m slow       # slow tests: training and the full end-to-end pipeline
```

## Results on real market data

See [docs/RESULTS.md](docs/RESULTS.md).

Break-of-structure + retest study (1h and 4h swing points: how often breaks are retested, which ones continue, and a tested definition): see [docs/BOS_RETEST.md](docs/BOS_RETEST.md). Re-run it with `propformer research-bos`.

Volume-profile (fixed range) strategy study: the nine setups (80 % rule, P/b/D shapes, LVN/HVN, thin profile) tested as exact rules on 30-minute data: see [docs/VOLUME_PROFILE.md](docs/VOLUME_PROFILE.md). Re-run it with `propformer research-vp`.

Market map (4-hour, daily, weekly and monthly volume profiles plus swing levels, read by the model like a robot vacuum's floor plan): what each layer does to price, whether the transformer can use it, and how to draw it for any coin: see [docs/MARKET_MAP.md](docs/MARKET_MAP.md). Re-run the study with `propformer research-map`; draw the map with `propformer explain-map --symbol BTCUSDT`.
