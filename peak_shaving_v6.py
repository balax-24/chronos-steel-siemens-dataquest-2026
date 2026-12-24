"""CHRONOS-STEEL v6, step 5: a demand-cap controller in which advance warning has a defined job.

The v5 controller cut the monthly peak no further with a perfect alarm than with none (results/grid_v6.json). Here the
two assets are treated according to how fast they can act:
  battery          50 kW / 100 kWh, follows the measured load inside the interval, needs no notice;
  deferrable load  80 kW, must be placed on standby at least one 15-minute interval ahead, then follows the load.
Standby is triggered by an alarm (for one hour) or, in every case including "no alarm", by an interval that was over the cap.

The month's demand cap starts at the best cap that was achievable in the PREVIOUS month (linear programme on past data)
and is raised only when it is broken. No parameter is fitted on the month being scored. Months: May-Dec 2018.

Two references put the result in context. "perfect_notice" always gives one interval of notice before a cap breach, the
best any alarm can do for this controller. The shift test moves each alarm series by a random whole number of days inside
the month: it keeps the number of alarms and their time of day but destroys the link to what the load was doing.
"""

import json
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import bmat, coo_matrix, diags, eye, identity

from physics_engine import load_full_telemetry
from prequential_v6 import BUDGET, alerts, budget_cutoff, calibrate, load_folds
from v6_fold_scores import EXPERTS

POWER, ENERGY, ETA = 12.5, 100.0, 0.96      # kWh per interval, kWh, one-way efficiency
SOC_MIN, SOC_MAX, SOC_START = 15.0, 90.0, 55.0
SHED, REPAY, BACKLOG = 20.0, 20.0, 140.0    # deferrable load: kWh per interval, repayment rate, most work owed
MONTHS = range(5, 13)


def best_cap(load):
    """Lowest monthly peak (kWh per interval) these assets could reach with perfect knowledge of the month."""
    n = len(load)
    I, Z, z1 = identity(n, format="csr"), coo_matrix((n, n)), coo_matrix((n, 1))
    step = eye(n, format="csr") - diags([np.ones(n - 1)], [-1], format="csr")
    # variables: discharge, charge, stored energy, deferred, repaid, work owed, peak
    A_ub = bmat([[-I, I, Z, -I, I, Z, coo_matrix(-np.ones((n, 1)))]])
    A_eq = bmat([[I / ETA, -ETA * I, step, Z, Z, Z, z1], [Z, Z, Z, -I, I, step, z1]])
    b_eq = np.zeros(2 * n)
    b_eq[0] = SOC_START
    owed = [(0, BACKLOG)] * (n - 1) + [(0, 0)]
    bounds = [(0, POWER)] * (2 * n) + [(SOC_MIN, SOC_MAX)] * n + [(0, SHED)] * n + [(0, REPAY)] * n + owed + [(0, None)]
    r = linprog(np.r_[np.full(2 * n, 1e-6), np.zeros(4 * n), 1.0], A_ub=A_ub, b_ub=-load, A_eq=A_eq, b_eq=b_eq,
                bounds=bounds, method="highs-ipm")
    assert r.success, r.message
    return float(r.x[-1])


def control(load, cap, warned):
    """Causal control of one month. warned[t] is True if an alarm issued before interval t is still active."""
    soc, owed, standby = SOC_START, 0.0, False
    net, on_standby, throughput = np.empty(len(load)), 0, 0.0
    for t, demand in enumerate(load):
        ready = standby or bool(warned[t])
        on_standby += ready
        excess = max(0.0, demand - cap)
        shed = min(excess, SHED, BACKLOG - owed) if ready else 0.0
        discharge = min(excess - shed, POWER, (soc - SOC_MIN) * ETA)
        room = max(0.0, cap - demand)
        charge = min(room, POWER, (SOC_MAX - soc) / ETA)
        repay = min(room - charge, REPAY, owed)
        soc += ETA * charge - discharge / ETA
        owed += shed - repay
        throughput += discharge
        net[t] = demand - shed - discharge + charge + repay
        standby = demand > cap            # the operator reacts to an interval that was over the cap
        cap = max(cap, net[t])            # a broken cap is already billed, so it becomes the new cap
    return {"peak": float(net.max()), "owed_at_end": owed, "standby_share": on_standby / len(load),
            "battery_kwh": throughput, "energy_change": float(net.sum() - load.sum())}


def warned_flags(issued, start, n):
    w = np.zeros(n, dtype=bool)
    for i in issued:
        w[max(0, i + 1 - start): max(0, i + 5 - start)] = True
    return w


def mean_cut(warned_by_month, caps, loads):
    return float(np.mean([4 * (loads[m].max() - control(loads[m], caps[m - 1], warned_by_month[m])["peak"]) for m in MONTHS]))


def shifted_cuts(job):
    seed, reps, warned_by_month, caps, loads = job
    rng = np.random.default_rng(seed)
    return [mean_cut({m: np.roll(w, 96 * int(rng.integers(1, len(w) // 96))) for m, w in warned_by_month.items()}, caps, loads)
            for _ in range(reps)]


def main():
    times, usage, _ = load_full_telemetry()
    kwh = np.asarray(usage, dtype=float)
    edge = {m: times.index(datetime(2018, m, 1)) for m in range(4, 13)} | {13: len(times)}
    folds = load_folds()
    calibrate(folds)
    issued = {"no_alarm": [], "sudden_rise": [], **{e: [] for e in EXPERTS}, "perfect_peak_alarm": []}
    for d in folds.values():
        cal, score = d["cal"], d["score"]
        issued["sudden_rise"] += alerts(score, score["ramp"], budget_cutoff(cal, cal["ramp"], BUDGET))[0]
        for k, e in enumerate(EXPERTS):
            issued[e] += alerts(score, score["p"][:, k], budget_cutoff(cal, cal["p"][:, k], BUDGET))[0]
        issued["perfect_peak_alarm"] += alerts(score, score["y"], 0.5)[0]

    loads = {m: kwh[edge[m]:edge[m + 1]] for m in range(4, 13)}
    with ProcessPoolExecutor(8) as pool:
        caps = dict(zip(loads, pool.map(best_cap, loads.values())))
        warned = {n: {m: warned_flags(i, edge[m], len(loads[m])) for m in MONTHS} for n, i in issued.items()}
        warned["perfect_notice"] = {m: loads[m] > caps[m - 1] for m in MONTHS}
        shift = {}
        for n in ("sudden_rise", *EXPERTS):
            null = np.concatenate(list(pool.map(shifted_cuts, [(s, 50, warned[n], caps, loads) for s in range(8)])))
            real = mean_cut(warned[n], caps, loads)
            shift[n] = {"cut_kw": round(real, 1), "shifted_mean_kw": round(float(null.mean()), 1),
                        "shifted_95th_kw": round(float(np.quantile(null, 0.95)), 1),
                        "p_value": round(float((1 + np.sum(null >= real - 1e-9)) / (1 + len(null))), 4)}
    months = {}
    for m in MONTHS:
        row = {"uncontrolled": round(4 * float(loads[m].max()), 1), "perfect_foresight": round(4 * caps[m], 1)}
        for name, w in warned.items():
            r = control(loads[m], caps[m - 1], w[m])
            row[name] = {**{key: round(float(v), 4) for key, v in r.items()}, "peak": round(4 * r["peak"], 1)}
        months[f"2018-{m:02d}"] = row
    rows = list(months.values())
    summary = {n: {"mean_monthly_peak_kw": round(float(np.mean([r[n]["peak"] for r in rows])), 1),
                   "mean_cut_kw": round(float(np.mean([r["uncontrolled"] - r[n]["peak"] for r in rows])), 1),
                   "share_of_possible_cut": round(sum(r["uncontrolled"] - r[n]["peak"] for r in rows)
                                                  / sum(r["uncontrolled"] - r["perfect_foresight"] for r in rows), 3),
                   "standby_share": round(float(np.mean([r[n]["standby_share"] for r in rows])), 4),
                   "energy_change_kwh": round(sum(r[n]["energy_change"] for r in rows), 1)} for n in warned}
    out = {"months": months, "summary": summary, "day_shift_test": shift,
           "mean_uncontrolled_kw": round(float(np.mean([r["uncontrolled"] for r in rows])), 1),
           "mean_perfect_foresight_kw": round(float(np.mean([r["perfect_foresight"] for r in rows])), 1),
           "assumptions": "Asset sizes and the 15-minute notice for deferrable load are assumptions, not site data."}
    Path("results/peak_shaving_v6.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    for n, r in summary.items():
        print(f"{n:20s}", r, shift.get(n, ""))


if __name__ == "__main__":
    main()
