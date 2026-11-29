"""Explain what the model reads off the market map at one decision bar.

Per channel saliency (|grad x input| summed over price bins, for P(TP) of long and of short), the
cross-attention profile over price bins, and a PNG heatmap with the model's TP/SL/timeout view.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch

from ..config import Config, MapConfig
from ..features.engineering import compute_atr
from ..strategy.signals import cost_r, expected_value
from ..types import CLASS_SL, CLASS_TP, MarketPanel
from .dataset import WindowDataset
from .train import apply_normaliser, module_from_trained


def bin_offsets_atr(mcfg: MapConfig) -> np.ndarray:
    """ATR offset of every bin centre from the close: bins evenly span close +/- span_atr x ATR."""
    n = mcfg.bins
    return ((np.arange(n) + 0.5) / n * 2.0 - 1.0) * mcfg.span_atr


def channel_names(predictor) -> list[str]:
    names = predictor.meta.get("map_channel_names")
    if names:
        return list(names)
    try:
        from ..features.market_map import map_channel_names

        return list(map_channel_names(predictor.map_cfg))
    except Exception:  # noqa: BLE001
        return [f"ch{i}" for i in range(predictor.members[0].map_channels)]


def explain_at(cfg: Config, predictor, panel: MarketPanel, fine: Optional[MarketPanel], symbol: str,
               when: Optional[str] = None) -> dict:
    """Run the model with attention capture + gradients at one bar. Returns a dict of arrays."""
    if not predictor.uses_map:
        raise ValueError("this model does not read the market map")
    if symbol not in predictor.symbols:
        raise ValueError(f"{symbol} is not a model symbol ({', '.join(predictor.symbols)})")
    a = predictor.symbols.index(symbol)
    p, X, avail = predictor._arrays(panel)
    L = predictor.lookback
    if when is None:
        t = p.T - 1
    else:
        ts = pd.Timestamp(when)
        ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
        t = int(np.searchsorted(p.index, ts, side="right")) - 1
    if t < L - 1 or t >= p.T:
        raise ValueError("chosen bar has no full lookback window")
    maps, avail = predictor._maps(p, fine, np.array([t]), avail)
    if not avail[t, a]:
        raise ValueError(f"{symbol} has no valid window/map at {p.index[t]}")

    nm, nb = predictor.members[0].map_channels, predictor.members[0].map_bins
    sal = {"long": np.zeros(nm), "short": np.zeros(nm)}
    attn = np.zeros(nb)
    pl, ps = np.zeros(3), np.zeros(3)
    rl = rs = 0.0
    k = len(predictor.members)
    for tm in predictor.members:
        Xn = apply_normaliser(X, tm.norm_mean, tm.norm_std, tm.clip)
        b = WindowDataset(Xn, avail, None, np.array([t]), L, maps=maps).get_batch(np.array([0]))
        net = module_from_trained(tm, "cpu")
        net.keep_attn = True
        mp = b["map"].clone().requires_grad_(True)
        out = net(b["x"], b["asset_mask"], mp)
        pls = (out["long_logits"][0, a] / tm.temp_long).softmax(-1)
        pss = (out["short_logits"][0, a] / tm.temp_short).softmax(-1)
        for side, pr in (("long", pls), ("short", pss)):
            g, = torch.autograd.grad(pr[CLASS_TP], mp, retain_graph=True)
            sal[side] += (g * mp).detach()[0, a].abs().sum(0).numpy() / k
        attn += net.last_map_attn[0, a].numpy() / k
        pl += pls.detach().numpy() / k
        ps += pss.detach().numpy() / k
        rl += float(out["long_r"][0, a]) / k
        rs += float(out["short_r"][0, a]) / k

    lb = cfg.labels
    atr = float(compute_atr(p, lb.atr_period)[t, a])
    close = float(p.close[t, a])
    sd = lb.sl_atr_mult * atr
    c = cost_r(close, sd, cfg.costs)
    ev = {"long": expected_value(pl, rl, lb.tp_r, c, cfg.strategy.ev_source),
          "short": expected_value(ps, rs, lb.tp_r, c, cfg.strategy.ev_source)}
    return {"symbol": symbol, "time": p.index[t], "close": close, "atr": atr, "map": maps[t, a].astype(np.float32),
            "channels": channel_names(predictor), "offsets_atr": bin_offsets_atr(predictor.map_cfg),
            "attn": attn, "saliency": sal, "p_long": pl, "p_short": ps, "ev": ev}


def top_zones(res: dict, n: int = 5) -> list[dict]:
    """Most attended price zones: price, ATR distance and the dominant channel there."""
    M, attn = res["map"], res["attn"]
    scale = np.maximum(np.abs(M).max(axis=0), 1e-9)  # per-channel scale so channels are comparable
    zones = []
    for i in np.argsort(-attn)[:n]:
        ch = int(np.argmax(np.abs(M[i]) / scale))
        off = float(res["offsets_atr"][i])
        zones.append({"bin": int(i), "attn": float(attn[i]), "atr_dist": off,
                      "price": res["close"] + off * res["atr"], "channel": res["channels"][ch]})
    return zones


def saliency_ranking(res: dict, side: str) -> list[tuple[str, float]]:
    s = res["saliency"][side]
    return [(res["channels"][i], float(s[i])) for i in np.argsort(-s)]


def plot_explanation(res: dict, out_path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    M, names, off = res["map"], res["channels"], res["offsets_atr"]
    scale = np.maximum(np.abs(M).max(axis=0, keepdims=True), 1e-9)
    img = (M / scale).T  # (channels, bins)
    fig, ax = plt.subplots(figsize=(13, 0.45 * len(names) + 4.5))
    ax.imshow(img, aspect="auto", cmap="viridis", origin="upper",
              extent=(-0.5, len(off) - 0.5, len(names) - 0.5, -0.5))
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ticks = np.linspace(0, len(off) - 1, min(9, len(off))).round().astype(int)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{off[i]:+.1f} ATR\n{res['close'] + off[i] * res['atr']:.6g}" for i in ticks], fontsize=8)
    ax.set_xlabel("price distance from close (ATR) / absolute price")
    ax.axvline((len(off) - 1) / 2, color="white", lw=0.8, ls="--")
    ax2 = ax.twinx()
    ax2.plot(np.arange(len(off)), res["attn"], color="red", lw=2, label="map attention")
    ax2.set_ylabel("attention weight")
    ax2.set_ylim(0, max(float(res["attn"].max()) * 1.2, 1e-6))
    ax2.legend(loc="upper right")

    def line(side: str, p: np.ndarray) -> str:
        return (f"{side:5s} TP {p[CLASS_TP]:.2f}  SL {p[CLASS_SL]:.2f}  TO {1 - p[CLASS_TP] - p[CLASS_SL]:.2f}  "
                f"EV {res['ev'][side]:+.2f}R")

    box = "\n".join([line("long", res["p_long"]), line("short", res["p_short"])])
    ax.text(0.01, 0.02, box, transform=ax.transAxes, family="monospace", fontsize=9, color="black",
            va="bottom", bbox=dict(boxstyle="round", fc="white", alpha=0.85))
    ax.set_title(f"{res['symbol']} @ {res['time']}  close {res['close']:.6g}  ATR {res['atr']:.4g}")
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path


def explain_map(cfg: Config, predictor, panel: MarketPanel, fine: Optional[MarketPanel], symbol: str,
                when: Optional[str] = None, out_dir: str | Path = "artifacts/explain", echo=print) -> Path:
    res = explain_at(cfg, predictor, panel, fine, symbol, when)
    tag = pd.Timestamp(res["time"]).strftime("%Y%m%dT%H%M")
    png = plot_explanation(res, Path(out_dir) / f"{symbol.replace('/', '_').replace(':', '_')}_{tag}.png")
    echo(f"{res['symbol']} @ {res['time']}  close {res['close']:.6g}  ATR {res['atr']:.4g}")
    for side, p in (("long", res["p_long"]), ("short", res["p_short"])):
        echo(f"  {side}: P(TP) {p[CLASS_TP]:.3f}  P(SL) {p[CLASS_SL]:.3f}  EV {res['ev'][side]:+.3f}R")
    echo("top attended zones:")
    for z in top_zones(res):
        echo(f"  price {z['price']:.6g}  ({z['atr_dist']:+.2f} ATR)  attn {z['attn']:.3f}  dominant: {z['channel']}")
    for side in ("long", "short"):
        echo(f"channel saliency for P(TP) {side} (|grad x input| summed over bins):")
        for name, v in saliency_ranking(res, side):
            echo(f"  {name:24s} {v:.4g}")
    echo(f"wrote {png}")
    return png
