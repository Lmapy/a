# Break of structure + retest: what the data says

The study covers 10 Binance USDⓈ-M perpetuals (BTC, ETH, SOL, XRP, BNB, DOGE, ADA, AVAX, LINK, LTC) on 1h and 4h candles, January 2021 to November 2026. All results are after fees and slippage. Definitions and thresholds were chosen on **2021–2024**, and only then checked on **2025–2026**.

## Bottom line

1. **A "retest" by itself is not a signal.** About 91–95 % of breaks come back to within 0.25 ATR of the broken level, and the median retest happens **on the very next candle**. Almost every break gets retested, so being retested tells you nothing.
2. **Buying or selling the plain retest loses money after costs.** On 1h it is negative for every swing size, including −0.10 R per trade in 2025–26 (t = −3.2). On 4h it is about breakeven to slightly negative.
3. **Waiting for the retest is no better than entering on the break.** The "chase" entry scored about the same.
4. **Two filters consistently help in both periods and both timeframes:** trading only **with the trend** (50/200 EMA), and using **larger swing points** (20-bar pivots on 1h, 10-bar pivots on 4h). On 1h, retests that arrive **2–8 candles after the break** and breaks that close **about 1 ATR or more past the level** also did better.
5. **Even the best filtered version is only around breakeven in 2025–26** (up to +0.05 R per trade on 130 trades, not statistically different from zero). It is a reasonable discretionary framework, but not a proven edge, and not enough on its own to pass a challenge.

## Definitions tested (exact)

| Term | Definition |
|---|---|
| ATR | 14-bar average true range at the break candle (`ATR_b`). |
| Swing high (strength k) | Bar `i` whose high is the highest of the `k` bars on each side, and strictly higher than the `k` bars before it. It only exists after bar `i+k` closes; nothing in the test uses it earlier. Swing lows mirror this. |
| Swing label | HH / LH (higher or lower than the previous swing high); HL / LL for swing lows. |
| Break of structure (BOS) | A candle **close** beyond the most recent unbroken swing high (bullish) or swing low (bearish). Each level can be broken once. |
| Break distance | How far that close is past the level, in ATR. |
| Trend-aligned | The break's direction matches the sign of EMA50 − EMA200 at the break candle. |
| Retest | The first candle within 48 (1h) or 30 (4h) candles after the break that trades back into the zone: level + z·ATR for a bullish break, level − z·ATR for a bearish one. |
| Retest trade | Limit entry at the zone edge (maker fee). Stop at level − s·ATR (bullish). Target r × risk. Time exit after 72 (1h) or 30 (4h) candles. If a candle touches both, the stop counts first. No target is counted on the entry candle. Costs: 0.02 % maker on entry and target, 0.055 % taker plus 0.07 % slippage on stops. |
| Chase trade | Enter at the break candle's close instead (taker fee), with the same stop and targets. |
| Baseline | The same stop/target geometry entered at random times. This gives the base rate any setup has to beat (about a 33 % win rate at 2 R). |

Grid tested: k ∈ {3, 5, 10, 20} on 1h and {2, 3, 5, 10} on 4h; zone z ∈ {0, 0.25, 0.5} ATR; stop s ∈ {0.5, 1.0} ATR; target r ∈ {1, 2, 3}.

## 1. Which swing points get retested?

Retest rate at zone z = 0.25 ATR, shown as 2021–24 / 2025–26:

| Swing strength | 1h | 4h |
|---|---|---|
| small (k = 3 on 1h, 2 on 4h) | 94.3 % / 94.7 % | 93.3 % / 93.8 % |
| k = 5 on 1h, 3 on 4h | 93.7 % / 94.4 % | 93.0 % / 93.6 % |
| k = 10 on 1h, 5 on 4h | 92.1 % / 93.6 % | 92.7 % / 92.1 % |
| large (k = 20 on 1h, 10 on 4h) | 91.0 % / 91.9 % | 92.0 % / 91.3 % |

- Bigger swings are retested slightly *less* often.
- A wider zone catches more retests (z = 0 → 91 %, z = 0.5 → 96.5 % on 1h, k = 3).
- What really decides it is **break distance**:
  - breaks that close within ~0.5 ATR of the level are retested 98–100 % of the time;
  - breaks that close ≥ 0.9 ATR past it are retested about 73–76 % of the time.

## 2. Does price continue after the retest?

| | 1h (best k = 20) | 4h (best k = 10) |
|---|---|---|
| Best retest config, 2021–24 | z 0.25, s 1.0, 1R: −0.010 R (t −0.6) | z 0.5, s 1.0, 3R: +0.049 R (t +1.3) |
| Same config, 2025–26 | −0.097 R | −0.028 R |
| Chase entry, 2021–24 / 2025–26 (2R) | −0.030 / −0.090 R | −0.004 / +0.003 R |
| Random-entry baseline (2R) | win ≈ 32–33 %, −0.07 to −0.26 R | win ≈ 28–33 %, −0.04 to −0.16 R |

The retest trade beats random entries, but only by roughly the cost of trading. Smaller swings (lower k) were worse in every case.

## 3. Which breaks do better? (2021–24, zone 0.25, stop 0.5 ATR, 2R)

| Split | 1h (k = 20) mean net R | 4h (k = 10) mean net R |
|---|---|---|
| Break distance: smallest quarter → largest quarter | −0.09, −0.12, −0.05, **+0.03** (≥ 0.93 ATR) | +0.01, −0.12, +0.04, −0.02 (no pattern) |
| Candles to retest: 1 / 2–3 / 4–8 / 9–16 / 17+ | −0.09 / +0.04 / **+0.13** / −0.02 / −0.18 | −0.02 / −0.02 / −0.15 / +0.18 / −0.05 (no pattern) |
| Trend-aligned vs counter-trend | **−0.04** vs −0.11 | **+0.04** vs −0.10 |
| Broken swing high was HH vs LH | **+0.03** vs −0.16 | +0.02 vs −0.10 |

Trend alignment is the only split that points the same way on both timeframes. Prominence, swing age, "change of character" and hour of day made little difference.

## 4. Rules fixed in advance and tested once on 2025–26

These rules were written down from the 2021–24 splits **before** looking at 2025–26. Zone 0.25 ATR, stop 1.0 ATR.

| Rule | 2021–24 trades | 2021–24 net R @ 2R | 2025–26 trades | 2025–26 net R @ 1R / 2R / 3R |
|---|---:|---:|---:|---|
| 1h, all breaks (reference) | 4,277 | −0.031 | 2,116 | −0.097 / **−0.104** / −0.087 |
| 1h **R1: trend-aligned only** | 2,558 | −0.009 | 1,245 | −0.071 / −0.042 / −0.001 |
| 1h **R2: R1 + retest 2–8 candles after the break** | 426 | +0.082 | 213 | −0.073 / +0.009 / −0.043 |
| 1h **R3: R2 + break ≥ 0.9 ATR past the level** | 251 | +0.026 | 130 | −0.059 / **+0.046** / **+0.083** |
| 4h, all breaks (reference) | 1,994 | +0.010 | 938 | −0.030 / −0.056 / −0.058 |
| 4h **R1: trend-aligned only** | 1,123 | +0.055 | 512 | −0.026 / +0.008 / **+0.055** |

What this shows:

- Filtering consistently turns a clear loser into roughly breakeven. On 1h at 2R in 2025–26 it moves from −0.10 R to about 0.
- No rule is statistically positive (all |t| < 1 in 2025–26).
- Larger targets (3R) did better than 1R everywhere, so let winners run.

## 5. If you trade it: the best-evidenced definition

| | 1h | 4h |
|---|---|---|
| Swing point | 20-bar pivot (20 candles each side) | 10-bar pivot |
| Valid break | Candle **close** beyond the latest unbroken swing, **in the 50/200 EMA trend direction**, ideally ≥ ~1 ATR past the level | Close beyond the latest unbroken swing, in the EMA trend direction |
| Retest entry | Limit at level ± 0.25 ATR. **Skip the next-candle retest**; only take a fill 2–8 candles after the break, and cancel after that | Limit at level ± 0.25 ATR |
| Stop | 1 ATR beyond the level (the other side) | 1 ATR beyond the level |
| Target | 2–3 R | 3 R |
| Honest expectation | about breakeven to slightly positive after fees; unproven | about breakeven to slightly positive after fees; unproven |

Paper-trade it before risking a challenge fee. A small sample can look good or bad by chance. Another option is to add these structure signals (distance to the last swing, BOS flags, trend alignment) as **features to the PropFormer transformer**, so the model learns when a retest is worth taking instead of using a fixed rule.

## Reproduce

```bash
propformer research-bos --timeframes 1h 4h --split 2025-01-01 --out artifacts/research/bos   # full grid (~15 s)
python scripts/bos_retest_rules.py data                                                         # the pre-registered rules
```

The full grid, baseline and feature tables are written to `artifacts/research/bos/` (`grid.csv`, `baseline.csv`, `features.csv`, `summary.md`).
