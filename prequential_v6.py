"""CHRONOS-STEEL v6, step 2: prequential forecasting and fair-budget evaluation.

Everything applied to a month uses only information available before each decision:
  * calibration  - Platt scaling with a Gaussian prior, fitted on already-elapsed blocks;
  * fusion       - fixed-share Bayesian mixture (Herbster & Warmuth, 1998), learning rate 1 (log loss is
                   1-exp-concave) and switching rate 1/2880 (about one regime change a month).
                   Neither value was tuned, and labels are used only after they are observable;
  * thresholds   - set on the preceding calibration block to a fixed alert budget, never on scored data.

All methods are compared at the SAME alert budget, including the sudden-rise baseline.
Model Confidence Set: Hansen, Lunde & Nason (2011), T_max statistic, day-block bootstrap.
"""

import json
from math import comb
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import average_precision_score

from v6_fold_scores import ALT_QUANTILES, EXPERTS, FOLDS, OUT

BUDGET = 1.46              # alerts per day, unchanged from v3-v5
SWITCH = 1.0 / 2880.0      # one switch per 30-day month of 15-minute slots
LABEL_DELAY = 7            # slots until "sustained peak within the hour" is fully observable
sigmoid = lambda z: 1.0 / (1.0 + np.exp(-z))
logit = lambda p: np.log(np.clip(p, 1e-4, 0.9999) / (1.0 - np.clip(p, 1e-4, 0.9999)))


def load_folds(prefix=""):
    z = np.load(OUT)
    fields = ("idx", "lead", "scores", "ramp", "days")
    folds = {f: {p: {k: z[f"{prefix}{f}_{p}_{k}"] for k in fields} for p in ("cal", "score")} for f in FOLDS}
    for d in folds.values():
        for b in d.values():
            b["y"] = (b["lead"] > 0).astype(float)
            b["days"] = int(b["days"])
    return folds


def fit_platt_map(x, y):
    """Platt scaling with priors slope~N(1, 0.5), intercept~N(0, 3); defined even with no positives."""
    def objective(t):
        z = t[0] * x + t[1]
        r = sigmoid(z) - y
        loss = np.sum(np.logaddexp(0, z) - y * z) + 2.0 * (t[0] - 1) ** 2 + t[1] ** 2 / 18.0
        return loss, np.array([r @ x + 4.0 * (t[0] - 1), r.sum() + t[1] / 9.0])
    return minimize(objective, [1.0, 0.0], jac=True, method="L-BFGS-B", bounds=[(0.05, 5.0), (None, None)]).x


def calibrate(folds):
    """Attach calibrated probabilities `p`; a fold may only use blocks that ended before it began."""
    history = []
    for f in FOLDS:
        cal, score = folds[f]["cal"], folds[f]["score"]
        past = [h for h in history if h["idx"][-1] + LABEL_DELAY <= cal["idx"][0]]
        y = np.concatenate([cal["y"]] + [h["y"] for h in past])
        params = [fit_platt_map(np.concatenate([logit(b["scores"][:, k]) for b in [cal, *past]]), y)
                  for k in range(cal["scores"].shape[1])]
        for b in (cal, score):
            b["p"] = np.column_stack([sigmoid(a * logit(b["scores"][:, k]) + c) for k, (a, c) in enumerate(params)])
        history.append(score)


def fixed_share(P, y, idx, w):
    """Causal mixture forecasts. A label updates the weights only LABEL_DELAY slots after its issue time."""
    out, head = np.empty(len(y)), 0
    for t in range(len(y)):
        while idx[head] + LABEL_DELAY <= idx[t]:
            w = w * (P[head] if y[head] else 1.0 - P[head])
            w = (1.0 - SWITCH) * w / w.sum() + SWITCH / len(w)
            head += 1
        out[t] = P[t] @ w
    return out, w


def alerts(b, s, cutoff):
    """Alerts with the project's one-hour refractory rule -> (issue slots, {onset slot: lead minutes})."""
    issued, caught, next_ok = [], {}, -1
    for j in np.flatnonzero(s >= cutoff):
        i = int(b["idx"][j])
        if i >= next_ok:
            issued.append(i)
            next_ok = i + 4
            if b["lead"][j]:
                caught.setdefault(i + int(b["lead"][j]), 15 * int(b["lead"][j]))
    return issued, caught


def budget_cutoff(b, s, budget=BUDGET):
    """Lowest cutoff whose alert count on this (past) block stays inside the budget. Uses no labels."""
    grid = np.unique(np.quantile(s, np.linspace(0.80, 0.9999, 300)))
    limit = round(budget * b["days"])
    return next((float(c) for c in grid if len(alerts(b, s, c)[0]) <= limit), float(grid[-1]) + 1e-9)


def events_of(b):
    return sorted({int(i + k) for i, k in zip(b["idx"], b["lead"], strict=True) if k})


def evaluate(folds, series, budget=BUDGET):
    """series[fold] = (calibration scores, scored-period scores)."""
    total, hits, issued_all = 0, {}, []
    per_fold = {}
    for f in FOLDS:
        cal, score = folds[f]["cal"], folds[f]["score"]
        issued, caught = alerts(score, series[f][1], budget_cutoff(cal, series[f][0], budget))
        total += len(issued)
        issued_all += issued
        hits |= caught
        per_fold[f] = {"events": len(events_of(score)), "caught": len(caught), "alerts": len(issued)}
    wf = sum(v["caught"] for k, v in per_fold.items() if k != "holdout")
    n = sum(v["events"] for v in per_fold.values())
    days = sum(folds[f]["score"]["days"] for f in FOLDS)
    return {"caught": len(hits), "events": n, "caught_may_oct": wf, "caught_nov_dec": per_fold["holdout"]["caught"],
            "alerts": total, "precision": round(len(hits) / max(1, total), 4),
            "false_alerts_per_day": round((total - len(hits)) / days, 3),
            "lead_30min_plus": sum(v >= 30 for v in hits.values()), "per_fold": per_fold}, hits, issued_all


def mcnemar(a, b, events):
    x = sum(e in a and e not in b for e in events)
    y = sum(e in b and e not in a for e in events)
    n = x + y
    p = 1.0 if n == 0 else min(1.0, 2.0 * sum(comb(n, k) for k in range(min(x, y) + 1)) / 2 ** n)
    return {"only_model": x, "only_baseline": y, "p_value": float(f"{p:.2g}")}


def recall_gain_ci(a, b, events, n_boot=5000, seed=7):
    """Day-clustered bootstrap: peaks on the same day are resampled together."""
    days = {}
    for e in events:
        days.setdefault(e // 96, []).append((e in a) - (e in b))
    blocks = [np.array(v) for v in days.values()]
    rng = np.random.default_rng(seed)
    d = [np.concatenate([blocks[k] for k in rng.integers(len(blocks), size=len(blocks))]).mean() for _ in range(n_boot)]
    return [round(float(q), 3) for q in np.quantile(d, (0.025, 0.975))]


def model_confidence_set(losses, names, level=0.10, block=7, n_boot=3000, seed=11):
    """MCS p-values from daily losses (days x models), circular block bootstrap of `block` days."""
    rng = np.random.default_rng(seed)
    n = len(losses)
    starts = rng.integers(n, size=(n_boot, int(np.ceil(n / block))))
    take = ((starts[..., None] + np.arange(block)) % n).reshape(n_boot, -1)[:, :n]
    mean, boot = losses.mean(0), losses[take].mean(1)
    alive, pvals, running = list(range(len(names))), {}, 0.0
    while len(alive) > 1:
        d = mean[alive] - mean[alive].mean()
        db = boot[:, alive] - boot[:, alive].mean(1, keepdims=True) - d
        se = np.sqrt((db ** 2).mean(0)) + 1e-15
        p = float(np.mean((db / se).max(1) >= (d / se).max()))
        running = max(running, p)
        worst = alive[int(np.argmax(d / se))]
        pvals[names[worst]] = round(running, 4)
        alive.remove(worst)
    pvals[names[alive[0]]] = 1.0
    return {"level": level, "p_values": pvals, "in_set": [m for m in names if pvals[m] >= level]}


def main():
    folds = load_folds()
    calibrate(folds)
    series = {e: {f: (folds[f]["cal"]["p"][:, k], folds[f]["score"]["p"][:, k]) for f in FOLDS}
              for k, e in enumerate(EXPERTS)}
    uniform, w, weights = np.ones(len(EXPERTS)) / len(EXPERTS), None, {}
    mixture = {}
    w = uniform
    for f in FOLDS:
        cal, score = folds[f]["cal"], folds[f]["score"]
        cal_mix, _ = fixed_share(cal["p"], cal["y"], cal["idx"], uniform)
        mix, w = fixed_share(score["p"], score["y"], score["idx"], w)
        mixture[f] = (cal_mix, mix)
        weights[f] = dict(zip(EXPERTS, np.round(w, 3).tolist(), strict=True))
    series["online_mixture"] = mixture
    series["equal_average"] = {f: (folds[f]["cal"]["p"].mean(1), folds[f]["score"]["p"].mean(1)) for f in FOLDS}
    series["sudden_rise"] = {f: (folds[f]["cal"]["ramp"], folds[f]["score"]["ramp"]) for f in FOLDS}

    events = [e for f in FOLDS for e in events_of(folds[f]["score"])]
    results, caught = {}, {}
    for name, s in series.items():
        results[name], caught[name], _ = evaluate(folds, s)
        results[name]["pr_auc_by_fold_mean"] = round(float(np.mean(
            [average_precision_score(folds[f]["score"]["y"], s[f][1]) for f in FOLDS])), 4)
    for name in series:
        if name != "sudden_rise":
            results[name]["vs_sudden_rise"] = {**mcnemar(caught[name], caught["sudden_rise"], events),
                                               "recall_gain_ci95": recall_gain_ci(caught[name], caught["sudden_rise"], events)}

    models = [m for m in series if m != "sudden_rise"]
    day = np.concatenate([folds[f]["score"]["idx"] // 96 for f in FOLDS])
    y = np.concatenate([folds[f]["score"]["y"] for f in FOLDS])
    _, d_id = np.unique(day, return_inverse=True)
    losses = []
    for m in models:
        p = np.clip(np.concatenate([series[m][f][1] for f in FOLDS]), 1e-6, 1 - 1e-6)
        losses.append(np.bincount(d_id, -(y * np.log(p) + (1 - y) * np.log(1 - p))) / np.bincount(d_id))
        results[m]["log_loss"] = round(float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()), 5)
    mcs = model_confidence_set(np.column_stack(losses), models)

    curve = {m: {str(b): evaluate(folds, series[m], b)[0]["caught"] for b in (0.5, 0.75, 1.0, 1.46, 2.0, 3.0)}
             for m in ("rapidminer", "physics", "online_mixture", "sudden_rise")}

    robustness = {}
    for q in (0.90, 0.925, 0.95, 0.975):
        g = folds if q == 0.95 else load_folds(f"q{q:g}_")
        ev = [e for f in FOLDS for e in events_of(g[f]["score"])]
        a, ha, _ = evaluate(g, {f: tuple(g[f][p]["scores"][:, 0] for p in ("cal", "score")) for f in FOLDS})
        b, hb, _ = evaluate(g, {f: tuple(g[f][p]["ramp"] for p in ("cal", "score")) for f in FOLDS})
        robustness[f"P{100 * q:g}"] = {"events": a["events"], "physics_caught": a["caught"], "physics_alerts": a["alerts"],
                                       "sudden_rise_caught": b["caught"], "sudden_rise_alerts": b["alerts"],
                                       **mcnemar(ha, hb, ev), "recall_gain_ci95": recall_gain_ci(ha, hb, ev)}

    report = {"protocol": {"alert_budget_per_day": BUDGET, "same_budget_for_all": True, "days": 245,
                           "caveat": "Nov-Dec 2018 was inspected while v1-v5 were developed, so it is a development "
                                     "holdout, not an untouched test set."},
              "models": results, "mixture_weights_end_of_fold": weights, "model_confidence_set": mcs,
              "recall_by_budget": curve, "peak_definition_robustness": robustness}
    Path("results/prequential_v6.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for m, r in results.items():
        print(f"{m:15s} {r['caught']}/{r['events']} ({r['caught_may_oct']}+{r['caught_nov_dec']}) alerts={r['alerts']} "
              f"prec={r['precision']} >=30m={r['lead_30min_plus']} AP={r['pr_auc_by_fold_mean']} LL={r.get('log_loss')} {r.get('vs_sudden_rise', '')}")
    print("MCS", mcs, "\ncurve", curve, "\nrobust", json.dumps(robustness, indent=1))


if __name__ == "__main__":
    main()
