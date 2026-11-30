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
from ..features.market_map import bin_offsets_atr
from ..strategy.signals import cost_r, expected_value
from ..types import CLASS_SL, CLASS_TP, MarketPanel
from .dataset import WindowDataset
from .forecast import forecast_probs, has_forecast
from .train import apply_normaliser, module_from_trained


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
    if not (predictor.uses_map or predictor.uses_forecast):
        raise ValueError("this model neither reads the market map nor has the forecast head")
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
    use_map = predictor.uses_map
    maps = None
    if use_map:
        maps, avail = predictor._maps(p, fine, np.array([t]), avail)
    if not avail[t, a]:
        raise ValueError(f"{symbol} has no valid window/map at {p.index[t]}")

    nm, nb = predictor.members[0].map_channels, predictor.members[0].map_bins
    fc_touch = fc_occ = None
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
        mp = b["map"].clone().requires_grad_(True) if use_map else None
        out = net(b["x"], b["asset_mask"], mp)
        if has_forecast(out):  # validation-calibrated forecast (same function as the predictor)
            tp_, op_ = forecast_probs(out, bin_offsets_atr(predictor.map_cfg), tm.lambda_touch, tm.lambda_occ,
                                      tm.clim_touch, tm.clim_occ)
            tp = tp_[0, a].detach().numpy() / k
            fc_touch = tp if fc_touch is None else fc_touch + tp
            if op_ is not None:
                op = op_[0, a].detach().numpy() / k
                fc_occ = op if fc_occ is None else fc_occ + op
        pls = (out["long_logits"][0, a] / tm.temp_long).softmax(-1)
        pss = (out["short_logits"][0, a] / tm.temp_short).softmax(-1)
        if use_map:
            for side, pr in (("long", pls), ("short", pss)):
                g, = torch.autograd.grad(pr[CLASS_TP], mp, retain_graph=True)
                sal[side] += (g * mp).detach()[0, a].abs().sum(0).numpy() / k
            attn += net.last_map_attn[0, a].numpy() / k
        pl += pls.detach().numpy() / k
        ps += pss.detach().numpy() / k
        rl += float(out["long_r"][0, a].detach()) / k
        rs += float(out["short_r"][0, a].detach()) / k

    lb = cfg.labels
    atr = float(compute_atr(p, lb.atr_period)[t, a])
    close = float(p.close[t, a])
    sd = lb.sl_atr_mult * atr
    c = cost_r(close, sd, cfg.costs)
    ev = {"long": expected_value(pl, rl, lb.tp_r, c, cfg.strategy.ev_source),
          "short": expected_value(ps, rs, lb.tp_r, c, cfg.strategy.ev_source)}
    res = {"symbol": symbol, "time": p.index[t], "close": close, "atr": atr,
           "map": maps[t, a].astype(np.float32) if use_map else None,
           "channels": channel_names(predictor) if use_map else [],
           "offsets_atr": bin_offsets_atr(predictor.map_cfg),
           "attn": attn, "saliency": sal, "p_long": pl, "p_short": ps, "ev": ev}
    if fc_touch is not None:
        res["forecast"] = _forecast_block(cfg, predictor, p, fine, t, a, fc_touch, fc_occ)
    return res


def _mean_attr(predictor, name: str) -> Optional[np.ndarray]:
    v = [getattr(m, name) for m in predictor.members if getattr(m, name) is not None]
    return np.mean(v, axis=0) if v else None


def _forecast_block(cfg: Config, predictor, p: MarketPanel, fine: Optional[MarketPanel], t: int, a: int,
                    touch: np.ndarray, occ: Optional[np.ndarray]) -> dict:
    """Predicted touch / occupancy, stored climatology and (when the future exists) the realized outcome."""
    from ..features.future_map import build_future_targets

    H = int(predictor.label_cfg.horizon_bars)
    mcfg = predictor.map_cfg
    off = bin_offsets_atr(mcfg)
    blk = {"horizon": H, "touch": touch, "occ": occ, "offsets": off,
           "clim_touch": _mean_attr(predictor, "clim_touch"),
           "clim_occ": None if occ is None else _mean_attr(predictor, "clim_occ"),
           "reach_prob": {}, "realized": None}
    for kk in (1, 2, 3):
        blk["reach_prob"][kk] = (float(touch[int(np.argmin(np.abs(off - kk)))]),
                                 float(touch[int(np.argmin(np.abs(off + kk)))]))
    if t + H <= p.T - 1:
        s0 = max(0, t - predictor.label_cfg.atr_period - 2)
        sub = MarketPanel(index=p.index[s0: t + H + 1], symbols=list(p.symbols), timeframe=p.timeframe,
                          **{n: getattr(p, n)[s0: t + H + 1] for n in
                             ("open", "high", "low", "close", "volume", "funding")})
        fp = predictor._align(fine) if fine is not None else None
        tg = build_future_targets(sub, fp, mcfg, predictor.label_cfg.atr_period, H)
        i = t - s0
        if bool(tg["ok"][i, a]):
            blk["realized"] = {"reach_up": float(tg["reach_up"][i, a]), "reach_dn": float(tg["reach_dn"][i, a]),
                               "occ": tg["occ"][i, a].astype(np.float64)}
    return blk


EMPTY_ZONE_FRAC = 0.05  # a zone whose strongest layer is below 5 % of that layer's peak counts as empty


def top_zones(res: dict, n: int = 5) -> list[dict]:
    """Most attended price zones: price, ATR distance and the dominant channel there."""
    if res.get("map") is None:
        return []
    M, attn = res["map"], res["attn"]
    scale = np.maximum(np.abs(M).max(axis=0), 1e-9)  # per-channel scale so channels are comparable
    zones = []
    for i in np.argsort(-attn)[:n]:
        rel = np.abs(M[i]) / scale
        ch = int(np.argmax(rel))
        name = res["channels"][ch] if rel[ch] >= EMPTY_ZONE_FRAC else "(empty: no layer here)"
        off = float(res["offsets_atr"][i])
        zones.append({"bin": int(i), "attn": float(attn[i]), "atr_dist": off,
                      "price": res["close"] + off * res["atr"], "channel": name})
    return zones


def saliency_ranking(res: dict, side: str) -> list[tuple[str, float]]:
    s = res["saliency"][side]
    return [(res["channels"][i], float(s[i])) for i in np.argsort(-s)]


def _plot_forecast(ax, fc: dict) -> None:
    off = fc["offsets"]
    w = float(off[1] - off[0]) if len(off) > 1 else 1.0
    ax.set_title(f"Where price can go in the next {fc['horizon']} bars")
    has_occ = fc.get("occ") is not None  # the reach kind has no occupancy bars
    ax2 = ax.twinx()
    r = fc.get("realized")
    if has_occ:
        ax2.bar(off, fc["occ"][1:-1], width=w * 0.9, color="tab:blue", alpha=0.25, label="predicted time-at-price")
    if r is not None:
        ax.axvspan(-r["reach_dn"], r["reach_up"], color="tab:green", alpha=0.12, label="realized range")
        if has_occ:
            ax2.step(off, r["occ"][1:-1], where="mid", color="black", lw=0.8, label="realized time-at-price")
    if has_occ:
        ax2.set_ylabel("share of time")
        ax2.set_ylim(0, max(float(fc["occ"].max()), float(r["occ"].max()) if r is not None else 0.0, 1e-3) * 1.3)
    else:
        ax2.set_yticks([])
    ax.plot(off, fc["touch"], color="tab:red", lw=2, label="P(touch) predicted")
    if fc.get("clim_touch") is not None:
        ax.plot(off, fc["clim_touch"], color="tab:red", lw=1.2, ls="--", label="P(touch) climatology")
    ax.axvline(0.0, color="gray", lw=0.8, ls=":")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("price distance from close (ATR)")
    ax.set_ylabel("P(price touches the bin)")
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8)
    if has_occ:
        ax.text(0.01, 0.03, f"occupancy outside the grid: below {fc['occ'][0]:.2f}  above {fc['occ'][-1]:.2f}",
                transform=ax.transAxes, fontsize=8)


def plot_explanation(res: dict, out_path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    M, names, off = res["map"], res["channels"], res["offsets_atr"]
    fc = res.get("forecast")
    rows = [("map", 0.45 * len(names) + 4.5)] * (M is not None) + [("fc", 4.2)] * (fc is not None)
    fig, axes = plt.subplots(len(rows), 1, figsize=(13, sum(h for _, h in rows)),
                             gridspec_kw={"height_ratios": [h for _, h in rows]}, squeeze=False)
    axes = axes[:, 0]
    title = f"{res['symbol']} @ {res['time']}  close {res['close']:.6g}  ATR {res['atr']:.4g}"
    k = 0
    if M is not None:
        ax = axes[k]
        k += 1
        scale = np.maximum(np.abs(M).max(axis=0, keepdims=True), 1e-9)
        img = (M / scale).T  # (channels, bins)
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
        ax.set_title(title)

    def line(side: str, p: np.ndarray) -> str:
        return (f"{side:5s} TP {p[CLASS_TP]:.2f}  SL {p[CLASS_SL]:.2f}  TO {1 - p[CLASS_TP] - p[CLASS_SL]:.2f}  "
                f"EV {res['ev'][side]:+.2f}R")

    box = "\n".join([line("long", res["p_long"]), line("short", res["p_short"])])
    axes[0].text(0.01, 0.02, box, transform=axes[0].transAxes, family="monospace", fontsize=9, color="black",
                 va="bottom", bbox=dict(boxstyle="round", fc="white", alpha=0.85))
    if fc is not None:
        _plot_forecast(axes[k], fc)
        if M is None:
            axes[0].set_title(f"{title}\n{axes[0].get_title()}")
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
    if res["map"] is not None:
        echo("top attended zones:")
        for z in top_zones(res):
            echo(f"  price {z['price']:.6g}  ({z['atr_dist']:+.2f} ATR)  attn {z['attn']:.3f}  dominant: {z['channel']}")
        for side in ("long", "short"):
            echo(f"channel saliency for P(TP) {side} (|grad x input| summed over bins):")
            for name, v in saliency_ranking(res, side):
                echo(f"  {name:24s} {v:.4g}")
    fc = res.get("forecast")
    if fc is not None:
        echo(f"where price can go in the next {fc['horizon']} bars (P(touch) predicted vs climatology):")
        off, ct = fc["offsets"], fc.get("clim_touch")
        for kk in (1, 2, 3):
            up, dn = fc["reach_prob"][kk]
            cu = f" (clim {ct[int(np.argmin(np.abs(off - kk)))]:.2f})" if ct is not None else ""
            cd = f" (clim {ct[int(np.argmin(np.abs(off + kk)))]:.2f})" if ct is not None else ""
            echo(f"  +{kk} ATR {up:.2f}{cu}   -{kk} ATR {dn:.2f}{cd}")
        r = fc.get("realized")
        if r is not None:
            echo(f"  realized: high reached {r['reach_up']:+.2f} ATR, low reached {-r['reach_dn']:+.2f} ATR")
    echo(f"wrote {png}")
    return png
