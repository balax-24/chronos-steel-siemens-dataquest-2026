"""CHRONOS-STEEL v6, step 4: conformal risk control, calibrated on the past and tested on the future.

v5 calibrated and tested on the same Nov-Dec events (leave-one-out) and allowed a +0.01 tolerance. Here the
threshold comes only from the 20 May-Oct peaks and is then applied unchanged to the 20 Nov-Dec peaks.
Rule (Angelopoulos et al., ICLR 2024), loss = 1 if a peak is missed:
    lambda_hat = sup { lambda : (n * miss_rate(lambda) + 1) / (n + 1) <= alpha }
The guarantee holds in expectation for exchangeable peaks. Seasons are not exactly exchangeable, so the test result
is reported as it falls, together with the number of alerts an operator would have to accept.
"""

import json
from pathlib import Path

import numpy as np

from prequential_v6 import alerts, calibrate, events_of, load_folds
from v6_fold_scores import EXPERTS, FOLDS

ALPHAS = (0.10, 0.15, 0.20, 0.25, 0.30, 0.40)


def event_scores(b, s):
    """Highest score in the hour before each peak; a threshold at or below it warns of that peak."""
    onset = b["idx"] + b["lead"]
    return np.array([s[(onset == e) & (b["lead"] > 0)].max() for e in events_of(b)])


def crc_threshold(cal_scores, alpha):
    n = len(cal_scores)
    allowed = int(np.floor(alpha * (n + 1) - 1 + 1e-9))  # misses permitted among the n calibration peaks
    return None if allowed < 0 else float(np.sort(cal_scores)[allowed])


def main():
    folds = load_folds()
    calibrate(folds)
    k = EXPERTS.index("rapidminer")
    cal = np.concatenate([event_scores(folds[f]["score"], folds[f]["score"]["p"][:, k]) for f in FOLDS[:-1]])
    b = folds["holdout"]["score"]
    s = b["p"][:, k]
    test = event_scores(b, s)
    rows = []
    for alpha in ALPHAS:
        lam = crc_threshold(cal, alpha)
        issued, caught = alerts(b, s, lam)
        rows.append({"alpha": alpha, "lambda": round(lam, 5), "calibration_miss_rate": round(float(np.mean(cal < lam)), 3),
                     "test_miss_rate": round(float(np.mean(test < lam)), 3), "within_target": bool(np.mean(test < lam) <= alpha),
                     "test_alerts_per_day": round(len(issued) / b["days"], 2), "test_precision": round(len(caught) / len(issued), 3)})
    out = {"model": "native RapidMiner suite", "calibration": "20 peaks, May-Oct 2018", "test": "20 peaks, Nov-Dec 2018",
           "smallest_controllable_alpha": round(1 / (len(cal) + 1), 4), "curve": rows}
    Path("results/crc_v6.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
