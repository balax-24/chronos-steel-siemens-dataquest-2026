"""CHRONOS-STEEL v6, step 3: what is the forecast worth to the controller?

The same causal CVaR-MPC and the same assets (80 kW deferrable load, 50 kW / 100 kWh battery, 120 kVAr capacitors,
60 kVA inverter) are run on Nov-Dec 2018 with different alarm sources:
  no_forecast   - MPC reacts only once demand is already high;
  sudden_rise   - baseline alarm at the same alert budget;
  rapidminer    - native RapidMiner suite;
  perfect_alarm - an oracle that alarms before every sustained peak (upper bound for any alarm model).
A linear programme with perfect foresight of the whole load gives the physical limit of these assets.
"""

import json
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import bmat, coo_matrix, diags, eye, identity

import smart_grid_cvar_mpc as sim
from advanced_pipeline import load_tcn_scores, row_indices
from dispatch_optimizer import DEFAULT_MAX_REBOUND, DEFAULT_MAX_SHED, fit_direct_forecasters
from peak_warning import TRAIN_END, VALIDATION_END, build_period
from physics_engine import build_causal_base_matrix, load_full_telemetry, with_fold_priors
from prequential_v6 import alerts, budget_cutoff, calibrate, load_folds
from v6_fold_scores import EXPERTS

NEVER = np.inf
_C = {}


def perfect_foresight(load_kwh, power=12.5, energy=100.0, eta=0.96):
    """Minimise the sum of the two monthly 15-minute peaks with full knowledge of the load."""
    n = len(load_kwh)
    month = (np.arange(n) >= 30 * 96).astype(int)
    I, Z = identity(n, format="csr"), coo_matrix((n, n))
    step = eye(n, format="csr") - diags([np.ones(n - 1)], [-1], format="csr")
    M = coo_matrix((np.ones(n), (np.arange(n), month)), shape=(n, 2))
    # variables: discharge, charge, soc, deferred, repaid, backlog, monthly peaks
    peak = bmat([[-I, I, Z, -I, I, Z, -M]])
    soc = bmat([[I / eta, -eta * I, step, Z, Z, Z, coo_matrix((n, 2))]])
    backlog = bmat([[Z, Z, Z, -I, I, step, coo_matrix((n, 2))]])
    soc0 = np.zeros(n)
    soc0[0] = 0.55 * energy
    end_backlog = np.full(n, 7.0 * DEFAULT_MAX_SHED)
    end_backlog[-1] = 0.0
    cost = np.r_[np.full(5 * n, 0.0), np.zeros(n), 1.0, 1.0]
    cost[:2 * n] = 1e-6
    bounds = ([(0, power)] * (2 * n) + [(0.15 * energy, 0.90 * energy)] * n + [(0, DEFAULT_MAX_SHED)] * n
              + [(0, DEFAULT_MAX_REBOUND)] * n + [(0, b) for b in end_backlog] + [(0, None)] * 2)
    r = linprog(cost, A_ub=peak, b_ub=-load_kwh, A_eq=bmat([[soc], [backlog]]), b_eq=np.r_[soc0, np.zeros(n)],
                bounds=bounds, method="highs-ipm")
    assert r.success, r.message
    return [round(4.0 * float(v), 1) for v in r.x[-2:]]


def _init(common):
    _C.update(common)


def run(job):
    name, scores, cutoff, extra = job
    return name, sim.simulate_smart_grid_v5(**_C, te_scores=scores, cutoff=cutoff, **extra)


def main():
    times, usage, tel = load_full_telemetry()
    t2i = {t: i for i, t in enumerate(times)}
    a, b = times.index(TRAIN_END), times.index(VALIDATION_END)
    th = float(np.quantile(usage[:a], 0.95, method="inverted_cdf"))
    X = with_fold_priors(build_causal_base_matrix(times, usage, tel), times, usage, a, th)
    train, _ = build_period(times, usage, th, 0, a)
    test, _ = build_period(times, usage, th, b, len(times))
    it, ie = row_indices(train, t2i), row_indices(test, t2i)
    q85, q50, reac = (np.column_stack([m.predict(X[ie]) for m in ms])
                      for ms in fit_direct_forecasters(X[it], usage, tel["lag_q"], it))
    common = dict(times=times, usage=usage, telemetry=tel, te_rows=test, t_to_i=t2i, direct_q85=q85, direct_q50=q50,
                  direct_reac=reac, tcn_q_fan=load_tcn_scores()["holdout_test_q_fan"], start_idx=b,
                  stop_idx=len(times), peak_threshold=th, s_kva_p95_train=0.0)

    folds = load_folds()
    calibrate(folds)
    cal, score = folds["holdout"]["cal"], folds["holdout"]["score"]
    assert np.array_equal(score["idx"], ie)
    k = EXPERTS.index("rapidminer")
    rm, rm_cut = score["p"][:, k], budget_cutoff(cal, cal["p"][:, k])
    ramp, ramp_cut = score["ramp"], budget_cutoff(cal, cal["ramp"])
    jobs = [
        ("no_forecast", np.zeros(len(ie)), NEVER, {}),
        ("sudden_rise", ramp, ramp_cut, {}),
        ("rapidminer", rm, rm_cut, {}),
        ("perfect_alarm", score["y"], 0.5, {}),
        ("rapidminer_no_inverter", rm, rm_cut, {"enable_q_inverter": False}),
        ("rapidminer_heatwave_12c", rm, rm_cut, {"ambient_c": 40.0}),
        ("rapidminer_battery_derated", rm, rm_cut, {"soc_max_frac": 0.55}),
        ("rapidminer_battery_outage", rm, rm_cut, {"bess_power_kw": 0.0, "bess_energy_kwh": 0.0, "enable_q_inverter": False}),
    ]
    with ProcessPoolExecutor(4, initializer=_init, initargs=(common,)) as pool:
        runs = dict(pool.map(run, jobs))
    limit = perfect_foresight(np.asarray(usage[b:], dtype=float))
    base = runs["rapidminer"]["monthly_peak_kw"][0]
    out = {"period": "2018-11-01 to 2018-12-31", "monthly_peak_kw_uncontrolled": base, "scenarios": runs,
           "perfect_foresight_monthly_peak_kw": limit,
           "alerts": {"rapidminer": len(alerts(score, rm, rm_cut)[0]), "sudden_rise": len(alerts(score, ramp, ramp_cut)[0])},
           "assumptions": "Asset sizes, the 560 kVA transformer rating and 28 C ambient are illustrative assumptions, not "
                          "site data. CO2 uses the dataset's own constant factor of 0.458 kg/kWh."}
    Path("results/grid_v6.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("uncontrolled", base, "perfect foresight", limit)
    for n, r in runs.items():
        print(f"{n:28s} monthly={r['monthly_peak_kw'][1]} peaks {r['remaining_peaks']}/{r['original_peaks']} left, PF viol "
              f"{r['orig_pf_violations']}->{r['ctrl_pf_violations']} kVA-{r['peak_kva_shaved']} hot {r['transformer_hotspot_ctrl_c']} "
              f"FAA-{r['transformer_faa_aging_reduction_pct']}% dE={r['energy_change_kwh']} dCO2={r['co2_change_kg']}")


if __name__ == "__main__":
    main()
