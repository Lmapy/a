# Volume-profile (fixed range) strategies: what the data says

This study tests the nine volume-profile strategies from the "Fixed Range Volume Profile" diagrams as exact rules. The data is 10 Binance USDⓈ-M perpetuals (BTC, ETH, SOL, XRP, BNB, DOGE, ADA, AVAX, LINK, LTC) on 30-minute candles, January 2021 to November 2026: 113,319 simulated trades on 43,066 profiles. Results are split into **2021–24 (DEV)** and **2025–26 (VAL)**.

## Bottom line

- **None of the nine strategies has an edge.** Every strategy loses after fees in both periods. The two positive cells (P-shape in DEV, b-shape in VAL, both on small samples) flip negative in the other period.
- **Most do worse than random even before fees.** With no edge, the average trade would be about 0 R before costs. Most setups come out between −0.04 and −0.35 R per trade before costs. Fees and slippage then remove another 0.05–0.3 R per trade, because these intraday stops are tight.
- **The "80 % rule" does not hold in crypto.** When the UTC day opens outside the prior day's value area and two 30-minute candles close back inside it, price reaches the other side of the value area that day **40–43 %** of the time, not 80 %. With a 3-day profile the rate falls to 22 %.

## How the rules were made objective

| Item | Definition |
|---|---|
| Profile | Built from 30-minute candles. Each candle's volume is spread evenly over its high–low range, using 50 price bins across the profile's range. |
| POC / value area | POC is the bin with the most volume. The value area grows outward from the POC, always taking the side with more volume, until it holds 70 % of the volume. VAH and VAL are its top and bottom. |
| "Fixed range" | **SESSION:** the previous UTC day. **ROLL3D:** the previous 3 days. Levels are fixed for the whole trading day and use only past data. |
| Shapes | **P:** POC in the top third. **b:** POC in the bottom third. **D:** POC in the middle third. **Double distribution:** two volume peaks at least 20 % of the range apart, with a trough under 50 % of the smaller peak; HVN-1/HVN-2 are the peaks and the LVN is the trough. **Thin zone:** a run of bins with less than 25 % of the average volume, covering at least 15 % of the range. |
| Trades | At most one trade per strategy, per direction, per symbol, per day. Closed at the end of the day if neither stop nor target is hit. If a candle touches both, the stop is counted first. Costs: taker 0.055 % plus 0.02 % slippage on market orders, maker 0.02 % on limit orders, plus 0.05 % stop slippage. |

How often each shape appears, SESSION / ROLL3D: D 33 % / 26 %, double distribution 48 % / 61 %, P 11 % / 8 %, b 8 % / 5 %.

The nine strategies (long side; shorts mirror):

1. **80 % rule.** The day opens below VAL, then two candles close back inside the value area. Buy at the second close. Stop below the day's low. Target VAH.
2. **D-shape range.** Price touches VAL, then a candle closes back above it. Buy. Targets are the POC (T1) and VAH (T2).
3. **D-shape breakout.** A close above VAH, then a retest. Limit buy at VAH. Stop 0.25 × value-area height below. Target 1 × value-area height above.
4. **P-shape.** Price pulls back to the POC from above. Limit buy at the POC. Stop 0.5 × value-area height below. Target 1 × height above.
5. **b-shape.** The mirror of P-shape: short when price rallies into the POC from below.
6. **LVN rejection.** Price touches the LVN from above, then a candle closes back above it. Buy. Target HVN-1.
7. **LVN break and retest.** A close crosses above the LVN, then price retests it. Limit buy at the LVN. Target HVN-1.
8. **HVN→HVN rotation.** Price at HVN-2, then a bullish close. Buy. Target HVN-1.
9. **Thin profile.** A close into a thin zone from below. Buy. Target the top of the zone.

## Results

All figures are mean R per trade.

| Strategy | Range | DEV trades | DEV before costs | DEV after costs | VAL trades | VAL before costs | VAL after costs |
|---|---|---:|---:|---:|---:|---:|---:|
| 80 % rule | ROLL3D | 2,896 | −0.035 | −0.077 | 1,393 | −0.035 | −0.087 |
| 80 % rule | SESSION | 3,964 | −0.054 | −0.107 | 1,744 | −0.095 | −0.161 |
| D-shape range (to VAH) | ROLL3D | 3,578 | −0.061 | −0.144 | 1,645 | −0.011 | −0.112 |
| D-shape range (to VAH) | SESSION | 6,287 | −0.079 | −0.180 | 2,693 | −0.094 | −0.221 |
| D-shape breakout | ROLL3D | 3,397 | −0.025 | −0.112 | 1,559 | +0.031 | −0.063 |
| D-shape breakout | SESSION | 5,906 | −0.104 | −0.251 | 2,584 | −0.058 | −0.224 |
| P-shape | ROLL3D | 677 | +0.078 | +0.025 | 273 | −0.146 | −0.211 |
| P-shape | SESSION | 1,133 | −0.103 | −0.225 | 497 | −0.173 | −0.331 |
| b-shape | ROLL3D | 401 | −0.087 | −0.143 | 254 | +0.105 | +0.049 |
| b-shape | SESSION | 731 | −0.064 | −0.179 | 394 | −0.147 | −0.385 |
| LVN rejection | ROLL3D | 5,193 | −0.043 | −0.134 | 2,659 | −0.104 | −0.218 |
| LVN rejection | SESSION | 5,821 | −0.069 | −0.183 | 3,092 | −0.106 | −0.252 |
| LVN break + retest | ROLL3D | 4,476 | −0.056 | −0.124 | 2,314 | −0.088 | −0.169 |
| LVN break + retest | SESSION | 5,361 | −0.085 | −0.194 | 2,881 | −0.141 | −0.275 |
| HVN→HVN rotation | ROLL3D | 7,548 | −0.090 | −0.165 | 3,763 | −0.061 | −0.152 |
| HVN→HVN rotation | SESSION | 7,597 | −0.126 | −0.233 | 3,889 | −0.118 | −0.252 |
| Thin profile | ROLL3D | 1,258 | −0.073 | −0.218 | 426 | −0.171 | −0.350 |
| Thin profile | SESSION | 1,791 | −0.227 | −0.461 | 581 | −0.351 | −0.653 |

The simulation's own conservative bias is at most about 0.05 R. It comes from counting the stop first when one candle touches both levels, and from ignoring the target on a limit order's fill candle. A seeded random walk confirms the size. That bias is far smaller than most of the losses above.

## Why it may not match what you see on charts

- **Crypto trades 24/7.** The 80 % rule and session profiles come from futures markets with a real open and close, where "opening outside value" means an overnight gap. In crypto, 00:00 UTC is just another minute, so the rule's premise is weak.
- **Chosen ranges look better in hindsight.** Traders anchor a fixed-range profile by eye, usually after the move. An objective rule (previous day, previous 3 days) is the only way to test it without hindsight. It may not match how you would anchor it.
- **Bars, not ticks.** Volume is spread across each 30-minute candle's range. That approximates a tick-level profile but does not reproduce it.
- **Costs dominate at this scale.** Intraday stops are tight, so a round trip costs 0.05–0.3 R. Even a small real edge would need a much wider stop or target to survive.

## Reproduce

```bash
propformer --set data.timeframe=30m download          # 30-minute history
propformer research-vp --split 2025-01-01 --out artifacts/research/vp
```

Outputs are written to `artifacts/research/vp/`: `trades.csv` (every trade), `stats.csv` (all strategies, ranges and directions) and `summary.md`.
