# Market map: can the model read volume profiles and market structure?

## The idea

The idea comes from a robot vacuum. It builds a floor plan, learns where the walls and open floor are, and plans its route from that. The market map gives the model the same kind of plan for price.

At every 4-hour close, each coin gets a price axis of 48 slots covering ±6 ATR around the current price. Nine layers sit on that axis:

| Layer | What it shows |
|---|---|
| `vp_4h`, `vp_1d`, `vp_7d`, `vp_30d` | Volume profile of the last 4 hours, day, week and month, built from 30-minute candles. |
| `tpo_7d` | Time spent at each price over the last week. |
| `res_unbroken`, `sup_unbroken` | Swing highs and lows (5- and 10-bar pivots) that have not been broken yet. |
| `flip_support`, `flip_resistance` | Broken levels: old resistance that may now act as support, and old support that may now act as resistance. |

Three questions were tested, all on data from before 2026-06-01. The June–November 2026 holdout was not touched.

1. What does each layer actually do to price? This was tested without a model, on 116,080 coin-bars.
2. Does the map tell you anything that recent volatility doesn't already tell you?
3. Does the transformer trade better with the map? This was tested in two ways: the map as an input, and the map as something the model must forecast.

## Bottom line

- **No walls.** An unbroken swing high just above price does not stop it rising. A swing low just below price does not stop it falling. The odds of travelling 1, 2 or 3 ATR are the same with or without the level (see `walls.png`).
- **No magnets.** Price reaches the weekly or monthly point of control (POC, the price with the most volume) no more often than any other price the same distance away. It looks like a magnet on charts only because nearby prices get touched anyway.
- **Hallways and rooms are real, but they are volatility in disguise.** At a low-volume node (LVN, a "hallway") price travels about 10 % further over the next 5 days. At a high-volume node (HVN, a "room") it lingers. However, once a simple model knows recent volatility, the map adds nothing: adding it made the forecast slightly *worse* in every test year.
- **No direction.** No map situation (value-area position, node, pocket, nearby level) produced a positive result after costs for longs or shorts in both periods.
- **The transformer agrees.**
  - As an input, the map gave no gain over three seeds, either in trading or in prediction accuracy.
  - When the model must also forecast where price will go, none of the versions traded better than the model without the map.
  - Its raw forecast was over-confident and worse than historical averages. After calibration it is about 1 % better than the averages. A simple volatility model does about as well, and the forecast says nothing about direction.
  - It leans on the weekly and monthly profiles and the weekly time-at-price layer, and largely ignores the swing levels.
- **How to use it:** treat the map as a picture of context, not a signal. The map stays **off** by default. You can still draw it for any coin with `propformer explain-map`.

## 1. What each layer does to price (no model)

**Data.** 10 coins on 4h bars from January 2021 to May 2026. DEV is 2021–2024 and VAL is January 2025 to May 2026.

**Method.**
- All outcomes are measured over the next 30 bars (5 days), in units of the 30-bar ATR.
- t-statistics are clustered by calendar month, because 5-day outcomes overlap.
- "R" uses the same 1.5-ATR stop and 3-ATR target as the transformer's labels.

| Robot-vacuum idea | Test | DEV | VAL | Verdict |
|---|---|---|---|---|
| A **wall** above (resistance) | P(price goes up ≥ 2 ATR) with unbroken resistance within 1 ATR above, vs all bars | 0.555 vs 0.536 | 0.501 vs 0.523 | no consistent effect |
| A **wall** below (support) | P(down ≥ 2 ATR) with support within 1 ATR below, vs all | 0.555 vs 0.546 | 0.578 vs 0.577 | no effect |
| A **magnet** (weekly POC 1–3 ATR away) | POC reached, vs any price at the same distance | 0.584 vs 0.583 | 0.605 vs 0.587 | no extra pull |
| A **magnet** (monthly POC 1–3 ATR away) | same test | 0.533 vs 0.568 | 0.535 vs 0.587 | slightly *less* than chance |
| An **air pocket** (thin weekly volume above) | P(up ≥ 2 ATR), thin vs thick volume above | 0.555 vs 0.532 | 0.513 vs 0.546 | flips sign |
| **Hallway** vs **room** (weekly LVN vs HVN at price) | 5-day high-to-low range (ATR), LVN / HVN vs all | 7.17 / 6.14 vs 6.47 | 6.67 / 6.11 vs 6.28 | real, but it is volatility (§2) |
| **Hallway** vs **room** | Share of the next 5 days spent within ±0.5 ATR of today's price, LVN / HVN vs all | 0.219 / 0.285 vs 0.255 | 0.209 / 0.264 vs 0.245 | real, but it is volatility (§2) |
| **Direction** | Net R of a long or short bracket in each map situation | no situation positive in both periods | | none |

Other details:

- **Above the weekly value area.** Price is more likely to fall 2 ATR from there (+4 to +6 percentage points), but it is also more likely to rise. The up-minus-down gap is +0.014 in DEV and −0.083 in VAL. That is bigger swings, not a direction.
- **Support just below did not protect longs.** With a swing low within 1 ATR below, the long bracket (stop 1.5 ATR below entry) did worse than average: −0.15 R vs −0.07 R in DEV, and −0.14 R vs −0.10 R in VAL. A stop placed just past an obvious level tends to get swept.
- **POC test method.** Each POC is compared with "any price at the same distance on the same side". That control is what removes the apparent magnet effect.

Charts are written to `artifacts/research/map/`: `walls.png`, `pockets.png`, `magnet.png` and `value_area.png`. A copy of the walls chart is at [img/map_walls.png](img/map_walls.png).

## 2. Does the map add anything beyond volatility?

**Model.** Ridge regression of log 5-day reach (up and down, in ATR), trained on all prior years and tested on each year.

**Inputs.**
- Volatility inputs: short- vs long-term ATR, the last 1-day and 5-day moves, the 30-bar range and the position in it.
- Map inputs: node density at price for all 4 profiles, value-area position, POC distance, thin or thick pockets, and the nearby-level flags.

R² is the share of the variation in reach explained on unseen data. BSS (Brier skill score) is the improvement over historical average odds of reaching each price slot; 0 means no better than averages.

| Test year | R² volatility | R² map | R² volatility + map | BSS volatility | BSS volatility + map |
|---|---:|---:|---:|---:|---:|
| 2022 | +0.016 | −0.004 | +0.002 | +0.012 | +0.005 |
| 2023 | +0.017 | −0.000 | +0.015 | +0.009 | +0.008 |
| 2024 | +0.026 | −0.002 | +0.023 | +0.015 | +0.015 |
| 2025 | +0.010 | +0.001 | +0.007 | +0.009 | +0.006 |
| 2026 (Jan–May) | −0.021 | −0.010 | −0.027 | −0.016 | −0.018 |

How far price travels over 5 days is barely predictable once it is measured in ATR (R² about 1–2 %). Volatility inputs explain that little. The map explains nothing on its own, and adding it to volatility made the forecast slightly worse every year.

## 3. The transformer with the map

### 3a. The map as an input (development walk-forward 2022-01 to 2026-05, three seeds)

| Seed | No map: trades / PF / avg R | With map: trades / PF / avg R |
|---|---|---|
| 42 | 623 / 1.03 / +0.026 | 772 / 1.02 / +0.012 |
| 43 | 585 / 1.15 / +0.095 | 843 / 1.10 / +0.061 |
| 44 | 941 / 1.09 / +0.055 | 650 / 1.08 / +0.055 |
| **Mean** | **PF 1.09, +0.059 R** | **PF 1.07, +0.043 R** |

Out-of-sample prediction loss was 0.8887 without the map and 0.8881 with it, which is identical. The holdout was not used.

### 3b. The map as a forecast target ("where will price go?")

**What the model forecasts.** A second output head predicts, on the same 48-slot price axis:
- the chance that price touches each slot within the next 5 days;
- the share of time price will spend in each slot.

**Why.** This makes the model build its own floor plan of reachable and unreachable prices. Training it jointly with the trade predictor might also sharpen the trade predictor.

**Calibration.** The forecast is pulled toward historical average odds. This tames over-confident forecasts. The amount is fitted on validation data, never on test data.

**Settings.** Turn it on with `market_map.forecast: true`. `market_map.forecast_kind: reach` selects a simpler variant that forecasts only how far price goes up and down.

**Trading.** Development walk-forward 2022-01 to 2026-05, three seeds. Each cell shows trades / PF / average R per trade. Prediction loss is the trade predictor's error on unseen data; lower is better. "Forecast head only" learns to forecast the map without seeing the current map.

| Seed | No map | Map as input | Forecast head only | Map + forecast head |
|---|---|---|---|---|
| 42 | 623 / 1.03 / +0.026 | 772 / 1.02 / +0.012 | 439 / 1.08 / +0.059 | 852 / 1.06 / +0.040 |
| 43 | 585 / 1.15 / +0.095 | 843 / 1.10 / +0.061 | 403 / 1.19 / +0.117 | 608 / 1.02 / +0.014 |
| 44 | 941 / 1.09 / +0.055 | 650 / 1.08 / +0.055 | 579 / 1.02 / +0.017 | 933 / 1.05 / +0.036 |
| **Mean** | **PF 1.09, +0.059 R** | **PF 1.07, +0.043 R** | **PF 1.10, +0.064 R** | **PF 1.05, +0.030 R** |
| Prediction loss | 0.8887 | 0.8881 | 0.8889 | 0.8864 |

The adoption rule was set before these runs: a version must beat "No map" on all three seeds, or by at least +0.03 R per trade on average.

- **Forecast head only:** better on two seeds and worse on one, +0.006 R on average. Not adopted.
- **Map + forecast head:** worse on two seeds, −0.028 R on average. Not adopted. Its prediction loss was slightly lower than "No map" on every seed, by 0.001–0.004 (about 0.3 %). That gain was too small to show up in trades.
- **Reach version** (map plus the simpler up/down head, seed 42 only): 811 trades, PF 0.99, −0.009 R. It had the lowest prediction loss of any run (0.8851) and the worst trades. A lower loss is not the same as better trades.

**Forecast quality.** Measured on unseen test data and averaged over the four folds.
- **BSS** compares the forecast with historical average odds. 0 means no better, and a negative value means worse.
- **AUC** measures ranking only. 0.5 is a coin flip and 1.0 is perfect.
- The calibrated seed-42 model is the same model as the raw seed-42 model (identical trades), so the raw-to-calibrated change is the calibration alone.

| | Map + forecast head, raw (3 seeds) | Forecast head only, raw (3 seeds) | Map + forecast head, calibrated (seed 42) | Reach version, calibrated (seed 42) |
|---|---:|---:|---:|---:|
| BSS, touch, all slots | −0.048 | −0.158 | +0.007 | +0.010 |
| BSS, touch, within ±3 ATR | −0.071 | −0.226 | +0.003 | +0.002 |
| Time-at-price skill | −0.007 | −0.033 | +0.003 | n/a |
| AUC, reaches +2 / −2 ATR | 0.53 / 0.55 | 0.55 / 0.57 | 0.54 / 0.55 | 0.54 / 0.58 |
| Direction (correlation with the 5-day move) | ≈ 0 | ≈ 0 | ≈ 0 | ≈ 0 |

What the table shows:
- **Raw forecasts were over-confident.** The model's own probabilities were worse than the averages. Most of the damage was in the first fold, which trains on 2021 alone: BSS −0.13 to −0.17 with the map, and about −0.36 without it.
- **Calibration fixes that, and shows how little is left.** The best mix on validation data gave the model's own forecast only 10–65 % of the weight (37 % on average); the historical averages got the rest. The mixed forecast is about 0.7 % better than the averages. The simpler reach version needed less shrinking (81 % weight) and scored about 1 % better.
- **That is about what volatility alone gives.** The volatility-only model in §2 scored about +0.006 on average over the same years. The transformer's floor plan is roughly a volatility read.
- **It can rank, slightly.** An AUC of 0.53–0.59 means it has some sense of when big moves are more likely, mostly for 3-ATR moves and for moves down. The model that never sees the map ranks at least as well as the ones that do.
- **No direction.** It cannot tell whether up or down is more likely.

### Example: the BTC map on 27 November 2026

![BTC market map and forecast](img/map_btc_example.png)

This picture comes from a final model with the map and the calibrated forecast head, trained on data before 2026-06-01. It reads the last bar in the data: BTC at 59,893 on 2026-11-27 at 20:00 UTC, with an ATR of 1,187. The outcome is not known yet, so this is a live reading, not a test.

**Top panel: the floor plan.** Each row is one layer; brighter means more volume, more time, or a level at that price.
- The weekly point of control is right at price (60,042), and most of the week's trading sat just above it, up to about 61,500.
- The monthly point of control is far above at about 66,900, at the top edge of the map.
- Unbroken swing highs sit at 64,493 and 65,680, and unbroken swing lows at 57,371 and 54,997.
- Old support that may now act as resistance fills 61,200–63,900 above and about 57,700–58,000 below.
- The red line shows where the model looked. It is close to flat: an even spread would be 0.021 per slot, and the line runs from 0.016 to 0.027. The peak is on the weekly value just above price.
- The box at the bottom left is the trade model's view, with the TP, SL and timeout chances and the expected R for a long and a short. Both are negative here, so there is no trade.

**Bottom panel: where price can go in the next 5 days.**
- The solid red line is the forecast chance of touching each price. The dashed line is the historical average for any bar.
- Past ±1 ATR the solid line sits below the dashed one, so the model expects a quieter five days than usual. For a 2-ATR drop (about 57,500) it gives 38 % against 53 % on average; for a 2-ATR rise (about 62,300), 48 % against 56 %.
- The blue bars show the forecast share of time at each price.

**ETH and SOL** at the same bar give almost the same forecast: 38–41 % for a 2-ATR drop and 47–53 % for a 2-ATR rise. Because every coin gets the same call, it is a market-wide volatility read, not something in each coin's own map. On ETH and SOL the model's attention went mostly to the empty edges of the map, which suggests nothing in the map stood out to it.

### What the model looks at

The test shuffles one layer at a time on unseen data and measures how much worse the model gets. This is the seed-42 forecast model, averaged over the four folds:

| Layer | Extra trade loss | Extra forecast error |
|---|---:|---:|
| `tpo_7d` | +0.0025 | +0.0064 |
| `vp_30d` | +0.0024 | +0.0049 |
| `vp_7d` | +0.0026 | +0.0038 |
| `flip_support` | +0.0010 | +0.0005 |
| `vp_4h`, `vp_1d`, `res_unbroken`, `sup_unbroken`, `flip_resistance` | ≈ 0 | ≈ 0 |
| whole map shuffled | +0.0068 | +0.0162 |

The model reads the weekly and monthly profiles and the weekly time-at-price layer. It treats the swing levels as noise, which matches §1. These effects are small: the whole map is worth less than 1 % of the loss.

## 4. How to use it

- **See the map for any coin.** Train a model with the map and the forecast head. This takes about an hour on a 4-core CPU.
  ```bash
  propformer --set market_map.enabled=true --set market_map.forecast=true train
  propformer --set market_map.enabled=true --set market_map.forecast=true explain-map --symbol BTCUSDT
  ```
  The PNG shows:
  - the nine layers across price;
  - where the model's attention went;
  - the forecast chance of reaching each price within 5 days, against the historical average;
  - for a past bar, what actually happened.
- **Re-run the price study** with `propformer research-map`. It refuses to use data after 2026-06-01 unless you pass `--allow-holdout`.
- **Reading the forecast.** Treat the bottom panel as a mild volatility gauge.
  - If the solid line sits under the dashed line, expect a little less travel than usual.
  - If it sits over the dashed line, expect a little more.
  - Its calls are only about 1 % better than the averages, so they are too weak to size trades on, and they say nothing about direction.
- **Practical rules from the data:**
  - Do not count on a level as a wall or a magnet.
  - Size stops and targets in ATR from volatility.
  - Expect bigger swings when price sits in a thin (low-volume) area, and more chop in a thick (high-volume) area. That is a volatility read, not a direction.
  - A stop placed just past an obvious swing level tends to get swept.

## Reproduce

```bash
propformer --set market_map.enabled=true download       # also fetches the 30-minute candles for the profiles
propformer research-map --out artifacts/research/map    # the price study (§1)
propformer --set market_map.enabled=true train --wf-only                                # map as input (§3a)
propformer --set market_map.enabled=true --set market_map.forecast=true \
           --set market_map.importance=true train --wf-only                             # forecast head + layer importance (§3b)
propformer --set market_map.enabled=true --set market_map.forecast=true \
           --set market_map.forecast_kind=reach train --wf-only                         # reach version (§3b)
```
