"""Figures for the v6 deck, dashboard and video. Every number is read from results/*.json or the dataset."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from peak_warning import VALIDATION_END
from physics_engine import load_full_telemetry
from prequential_v6 import alerts, budget_cutoff, calibrate, load_folds
from v6_fold_scores import EXPERTS

OUT = Path("results/figures_v6")
INK, MUTED, GRID, NEUTRAL = "#191919", "#5f5f5f", "#e4e4e4", "#a8a8a8"
BLUE, ORANGE, PALE = "#257de0", "#f47230", "#9dc8f7"
NAMES = {"rapidminer": "RapidMiner suite", "physics": "Physics features + trees", "hmm_gbdt": "HMM features + boosting",
         "tcn": "TCN (deep)", "patch": "Patch transformer (deep)", "ssm": "State-space net (deep)",
         "online_mixture": "Online Bayesian mixture", "equal_average": "Equal average of all six",
         "sudden_rise": "Sudden-rise rule (baseline)"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": INK, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.axisbelow": True, "grid.color": GRID, "legend.frameon": False})
load = lambda n: json.loads(Path(f"results/{n}.json").read_text(encoding="utf-8"))


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def example_day(times, usage):
    """The longest-lead RapidMiner warning in Nov-Dec, shown with the day it happened."""
    folds = load_folds()
    calibrate(folds)
    k, d = EXPERTS.index("rapidminer"), folds["holdout"]
    cut = budget_cutoff(d["cal"], d["cal"]["p"][:, k])
    _, caught = alerts(d["score"], d["score"]["p"][:, k], cut)
    a = times.index(VALIDATION_END)
    th = float(np.quantile(usage[:times.index(VALIDATION_END.replace(month=9))], 0.95, method="inverted_cdf")) * 4
    clean = [e for e in caught if max(usage[e - 8:e]) * 4 < th]  # load has not yet crossed the threshold when warned
    onset = max(clean, key=lambda e: (caught[e], -e))
    x = np.arange(onset - 20, onset + 20)
    warn = onset - caught[onset] // 15
    assert x[0] >= a
    y = 4 * np.asarray(usage)[x]
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.plot(x, y, color=BLUE, lw=2)
    ax.axhline(th, color=MUTED, lw=1.2, ls=(0, (4, 3)))
    ax.text(x[0], th + 8, f"Peak threshold {th:.0f} kW", color=MUTED, va="bottom")
    ax.plot(warn, 4 * usage[warn], "o", ms=11, color=ORANGE, mec="white", mew=2)
    ax.annotate(f"Warning at {times[warn]:%H:%M}", (warn, 4 * usage[warn]), xytext=(-14, 34), textcoords="offset points", ha="right")
    ax.plot(onset, 4 * usage[onset], "o", ms=11, color=BLUE, mec="white", mew=2)
    ax.annotate(f"Peak starts {times[onset]:%H:%M}", (onset, 4 * usage[onset]), xytext=(-14, 12), textcoords="offset points", ha="right")
    ax.set_xticks(x[::4], [f"{times[i]:%H:%M}" for i in x[::4]])
    ax.set_ylabel("Demand (kW)")
    ax.set_ylim(0, max(y.max(), th) * 1.15)
    ax.grid(axis="y")
    ax.set_title(f"{times[onset]:%d %B %Y}: {caught[onset]} minutes of notice", loc="left", fontweight="bold")
    save(fig, "example_day")


def co2_rounding(usage, tel):
    pts = np.unique(np.column_stack([np.round(usage, 1), 1000 * tel["co2"]]), axis=0)
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.plot([0, 158], [0, 0.458 * 158], color=ORANGE, lw=2, label="0.458 kg per kWh")
    ax.scatter(pts[:, 0], pts[:, 1], s=9, color=BLUE, label="Recorded CO₂ (rounded to 10 kg)")
    ax.set(xlabel="Energy in 15 minutes (kWh)", ylabel="CO₂ (kg)", xlim=(0, 160), ylim=(-2, 78))
    ax.grid(axis="y")
    ax.legend(loc="upper left")
    save(fig, "co2_rounding")


def leaderboard(r):
    order = sorted(r["models"], key=lambda m: (r["models"][m]["caught"], -r["models"][m]["alerts"]))
    v = [r["models"][m]["caught"] for m in order]
    fig, ax = plt.subplots(figsize=(10.5, 5))
    ax.barh(range(len(order)), v, height=0.62,
            color=[NEUTRAL if m == "sudden_rise" else BLUE if m == "rapidminer" else PALE for m in order])
    for i, m in enumerate(order):
        ax.text(v[i] + 0.4, i, f"{v[i]}   ({r['models'][m]['alerts']} alerts)", va="center")
    ax.set_yticks(range(len(order)), [NAMES[m] for m in order])
    ax.set(xlim=(0, 40), xlabel="Peaks warned in advance, out of 40")
    ax.spines["left"].set_visible(False)
    ax.tick_params(length=0)
    save(fig, "leaderboard")


def mixture_weights(r):
    folds = list(r["mixture_weights_end_of_fold"])
    w = np.array([[r["mixture_weights_end_of_fold"][f][e] for f in folds] for e in EXPERTS])
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    ax.imshow(w, cmap=LinearSegmentedColormap.from_list("b", ["#f4f9ff", "#9dc8f7", "#257de0", "#0e3d7e"]), vmin=0, vmax=1, aspect="auto")
    for i in range(w.shape[0]):
        for j in range(w.shape[1]):
            ax.text(j, i, f"{100 * w[i, j]:.0f}%", ha="center", va="center", color="white" if w[i, j] > 0.55 else INK)
    ax.set_xticks(range(len(folds)), ["May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov–Dec"])
    ax.set_yticks(range(len(EXPERTS)), [NAMES[e] for e in EXPERTS])
    ax.set_xticks(np.arange(-0.5, len(folds)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(EXPERTS)), minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="both", length=0)
    ax.spines[:].set_visible(False)
    save(fig, "mixture_weights")


def robustness(r):
    d = r["peak_definition_robustness"]
    fig, ax = plt.subplots(figsize=(9.2, 4.2))
    for i, (k, v) in enumerate(d.items()):
        a, b = 100 * v["sudden_rise_caught"] / v["events"], 100 * v["physics_caught"] / v["events"]
        ax.plot([a, b], [i, i], color=GRID, lw=4, zorder=1)
        ax.scatter(a, i, s=120, color=NEUTRAL, zorder=2, clip_on=False, label="Sudden-rise rule" if i == 0 else None)
        ax.scatter(b, i, s=120, color=BLUE, zorder=2, clip_on=False, label="Model" if i == 0 else None)
        ax.text(a - 2, i, f"{int(a + 0.5)}%", ha="right", va="center")
        ax.text(b + 2, i, f"{int(b + 0.5)}%", ha="left", va="center")
    ax.set_yticks(range(len(d)), [f"Top {100 - float(k[1:]):g}% of load  ({v['events']} peaks)" for k, v in d.items()])
    ax.set(xlim=(0, 100), ylim=(-0.6, len(d) - 0.1), xlabel="Peaks caught (%)")
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.16))
    ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x")
    save(fig, "robustness")


def forecast_value(g):
    q = g["summary"]
    rows = [("No control", g["mean_uncontrolled_kw"], NEUTRAL), ("Control, no warning", q["no_alarm"]["mean_monthly_peak_kw"], PALE),
            ("With sudden-rise rule", q["sudden_rise"]["mean_monthly_peak_kw"], PALE),
            ("With RapidMiner warnings", q["rapidminer"]["mean_monthly_peak_kw"], BLUE),
            ("With perfect notice", q["perfect_notice"]["mean_monthly_peak_kw"], PALE),
            ("Physical limit", g["mean_perfect_foresight_kw"], NEUTRAL)]
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    y = range(len(rows))[::-1]
    ax.barh(y, [r[1] for r in rows], height=0.6, color=[r[2] for r in rows])
    for i, r in zip(y, rows, strict=True):
        ax.text(r[1] + 6, i, f"{r[1]:.0f}", va="center")
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set(xlim=(0, 620), xlabel="Average monthly peak demand, May–Dec 2018 (kW)")
    ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)
    save(fig, "forecast_value")


def main():
    times, usage, tel = load_full_telemetry()
    r = load("prequential_v6")
    example_day(times, usage)
    co2_rounding(np.asarray(usage), tel)
    leaderboard(r)
    mixture_weights(r)
    robustness(r)
    forecast_value(load("peak_shaving_v6"))
    print(f"wrote {len(list(OUT.glob('*.png')))} figures to {OUT}")


if __name__ == "__main__":
    main()
