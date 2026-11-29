# Results on real market data

These numbers come from running PropFormer on real Binance USDⓈ-M perpetual futures history. Read them before trusting the system with money.

**Bottom line:** the transformer has measurable, well-calibrated forecasting skill and beats both a linear baseline and a plain trend rule. After costs, though, the edge in the shipped 4h configuration is thin: about +0.03 R per trade, profit factor ≈ 1.03 over 4.4 years of out-of-sample data. That is not enough to pass a 10 % / 5 % two-step challenge reliably, and the go-live gate correctly refuses live trading on these results. The risk layer, on the other hand, did its job: **zero firm-rule breaches in every simulated challenge attempt, including attempts driven by a losing model.**

## Setup

| Item | Value |
|---|---|
| Data | Binance USDⓈ-M perpetuals (bulk archive), 2021-01-01 → 2026-11-27, with funding rates |
| Universe | BTC, ETH, SOL, XRP, BNB, DOGE, ADA, AVAX, LINK, LTC (USDT perps) |
| Costs | taker 0.055 % per fill, slippage 0.02 % per fill, extra 0.05 % on stop fills, real funding |
| Trade structure | stop 1.5 × ATR, take-profit 3 × ATR (2 R), time exit; entry at the next bar open |
| Firm rules | `configs/firms/two_step_10_5.yaml`: 10 % then 5 % target; 5 % daily loss of the initial balance (from the reset balance); 10 % static max loss; 5 trading days minimum per phase. Each phase is capped at 120 days in the simulation. |
| Risk | shipped defaults: 0.5 % per trade, 2 % max open risk, internal buffers at 60 % / 75 % of the firm's daily / max allowance, 2 % soft daily stop |

## Protocol (how over-fitting was avoided)

- **Walk-forward, purged and embargoed.** Expanding training window; the first year is training only. There are four test folds, and each covers about 13 months the model never saw. A gap of `horizon + embargo` bars separates each training segment from its validation/test data.
- **Development period: 2022-01-21 → 2026-05-31.** Every choice (timeframe, threshold, exits, model size) was made on this period only.
- **Holdout: 2026-06-01 → 2026-11-27.** This period was evaluated once, with a model trained only on data before 2026-06-01, using the shipped `configs/default.yaml`.
- Results are reported for every configuration tried, including the ones that did not work.

## 1. Development period: portfolio backtests

These come from the full backtester: one position per symbol, at most 4 open positions, cooldowns, guard halts, fees, slippage and funding. Eval mode is used, so firm stop-outs are off; the challenge column uses the real firm rules.

| Configuration | Trades | Win rate | Profit factor | Avg R | Return | Max DD | Challenge pass rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1h bars, transformer, EV ≥ 0.10 | 787 | 34.4 % | 0.87 | −0.071 | −26.1 % | 36.8 % | 0.5 % (230 attempts) |
| 4h bars, transformer, EV ≥ 0.10 | 624 | 37.8 % | 1.03 | +0.022 | +4.7 % | 19.8 % | 4.7 % (228) |
| **4h, EV ≥ 0.10, no early exits (shipped)** | 623 | 37.7 % | 1.03 | +0.026 | +5.9 % | 19.0 % | 4.7 % (228) |
| 4h, EV ≥ 0.20 | 203 | 33.0 % | 0.79 | −0.136 | −13.4 % | 15.9 % | 0 % |
| 4h, EV ≥ 0.30 | 43 | 34.9 % | 0.85 | −0.103 | −2.2 % | 9.3 % | 0 % |

The breakeven win rate for a 2 R bracket after costs is about 35.5 %. The 4h model clears it by about 2 points.

**Every challenge failure was "did not reach the target within the 120-day cap".** There was no daily-loss breach and no max-loss breach in any attempt. Losing streaks hit the internal guard first, which halts trading, so the account is never blown.

## 2. Development period: does the model have skill?

This is a bar-level analysis. Each bar is scored with the realized outcome of the bracket, net of costs, and selection rules are compared. Neighbouring bars overlap, so these figures overstate how many independent trades there are. Use them to rank approaches, not to estimate profit (section 1 is the honest P&L).

| Selection rule | 1h trades | 1h mean net R | 4h trades | 4h mean net R |
|---|---:|---:|---:|---:|
| Every bar, both sides (base rate) | 765,276 | −0.146 | 187,974 | −0.067 |
| Model's best side, EV ≥ 0 | 45,673 | −0.056 | 22,200 | +0.002 |
| Model, EV ≥ 0.1 | 6,450 | −0.081 | 5,675 | +0.019 |
| Model, EV ≥ 0.1 and trend agrees | 3,045 | −0.019 | 3,998 | +0.043 |
| Trend rule only (EMA 10d vs 40d, no model) | 382,638 | −0.131 | 93,987 | −0.062 |
| Median cost of a round trip | | 0.128 R | | 0.061 R |

**Calibration on 4h**, predicted P(take-profit) vs realized, by quantile bin: 0.256 → 0.258, 0.317 → 0.300, 0.366 → 0.331, 0.433 → 0.426. The probabilities mean what they say. That is why the expected-value filter works at all.

What this shows:

- The model's picks beat random entries by about 0.07–0.09 R per trade on both timeframes. That is genuine skill.
- On 1h bars, costs (0.13 R per round trip) exceed that skill. On 4h bars the stop is wider, costs fall to 0.06 R, and the skill survives, barely. That is why 4h is the default.
- The stricter thresholds that look great bar-by-bar (EV ≥ 0.3 shows +0.66 R on 291 bars) collapse at portfolio level: a few events repeated over many bars.

## 3. Walk-forward folds (4h, quick per-fold trade statistics)

| Test fold | Transformer, 10 symbols | Linear baseline | Transformer, 20 symbols, 3-seed ensemble |
|---|---|---|---|
| 2022-01 → 2023-02 | −0.193 R × 561 | −0.038 R × 12,628 | −0.206 R × 1,391 |
| 2023-02 → 2024-03 | +0.072 R × 2,033 | −0.060 R × 11,205 | −0.002 R × 3,998 |
| 2024-03 → 2025-04 | +0.201 R × 82 | +0.058 R × 8,791 | (stopped) |
| 2025-04 → 2026-05 | +0.174 R × 1,287 | −0.051 R × 9,954 | (stopped) |

The 20-symbol ensemble was no better on its first two folds and was stopped to save compute. Whether more symbols help is still an open question, worth re-testing on a GPU. 2022 was a losing year for every configuration.

## 4. Holdout: 2026-06-01 → 2026-11-27 (evaluated once)

_Holdout evaluation in progress; results will be added here._

## 5. What this means for your accounts

- **Do not go live with this model as-is.** The gate needs profit factor ≥ 1.10 and a challenge pass rate ≥ 40 % on your own out-of-sample report. This model reached 1.03 and 4.7 %. `propformer live` will refuse, and that is the intended behaviour.
- **The risk layer is the part you can rely on today.** Across hundreds of simulated attempts it never let a daily or max-loss rule break. That matters even more on a funded account, where survival is the whole game.
- **Do not raise risk to "speed up" a pass.** With a thin edge, the Monte-Carlo sweep's raw optimum drifts to the largest risk tested. That is gambling for variance, not edge. The pipeline now caps its recommendation at your base risk when profit factor is below the gate (`edge_too_weak_for_more_risk` in `challenge_summary.json`).

## 6. Where to look for more edge (next experiments)

Run these on your own machine (a GPU helps). Judge each one with the same walk-forward + holdout protocol, never by in-sample numbers.

1. **More history.** Add 2019–2020 data (`data.start`), so the first test fold is not trained on a single year.
2. **Bigger ensembles** (`train.n_seeds: 5`) and the full-size model (`model.d_model: 96`, 3 + 2 layers) on a GPU.
3. **Lower execution costs.** If your prop account offers maker rebates or lower fees, set `costs` accordingly. Cost is the single biggest lever: halving it roughly doubles the net edge.
4. **Longer brackets** (e.g. `sl_atr_mult: 2.0`, `tp_atr_mult: 4.0`, `horizon_bars: 42`): each R is cheaper to trade.
5. **A firm with no time limit, or lower targets.** With a small positive edge, the main enemy is time, not drawdown. The simulator shows this directly: every failure here was the time cap.
6. **Paper-trade** (`propformer paper`) for several weeks and compare live fills to the backtest before risking a fee.

## Reproduce

```bash
propformer download
propformer --set data.end=2026-06-01 --set train.n_seeds=1 train --wf-only   # development-period walk-forward (single model, as evaluated)
propformer --set data.end=2026-06-01 challenge         # portfolio backtest + challenges + Monte Carlo
```
