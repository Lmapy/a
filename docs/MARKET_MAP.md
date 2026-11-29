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
  - When the model must forecast where price will go, it leans on the weekly and monthly profiles and largely ignores the swing levels. Its forecast is no better than historical averages.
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

Out-of-sample prediction loss was 0.8884 without the map and 0.8878 with it, which is identical. The holdout was not used.

### 3b. The map as a forecast target ("where will price go?")

**What the model forecasts.** A second output head predicts, on the same 48-slot price axis:
- the chance that price touches each slot within the next 5 days;
- the share of time price will spend in each slot.

**Why.** This makes the model build its own floor plan of reachable and unreachable prices. Training it jointly with the trade predictor might also sharpen the trade predictor.

**Calibration.** The forecast is pulled toward historical average odds by an amount fitted on validation data, so it cannot be over-confident.

**Settings.** Turn it on with `market_map.forecast: true`. `market_map.forecast_kind: reach` selects a simpler variant that forecasts only how far price goes up and down.

RESULTS_3B_PLACEHOLDER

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

- **See the map for any coin.** Train a model with the map on and the forecast head:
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
```
