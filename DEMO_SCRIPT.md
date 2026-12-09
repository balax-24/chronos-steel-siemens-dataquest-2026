# Three-Minute Judging Pitch & Live Demo Script (CHRONOS-STEEL v3)

**0:00–0:25 · Hook & The 3-Way Industrial Crisis.**
"Most student energy entries predict electricity usage 15 minutes ahead — where naive persistence already scores 5.88 kWh MAE and gives operators zero actionable lead time. In a real Electric Arc Furnace steel plant like Gwangyang, shift operators face three coupled grid crises simultaneously: sustained 45-minute demand-ratchet peaks, inductive power-factor collapse below 90 percent in 45 percent of active furnace intervals pushing peak substation load to 701 kVA, and shifting Scope-2 carbon intensity. **CHRONOS-STEEL v3** solves all three jointly inside Siemens ICX RapidMiner AI Studio."

**0:25–1:00 · Live Shift Replay & Non-Crossing Quantile Fan (`results/command_center.html`, Section 1).**
Open Section 1 of `results/command_center.html` (and note the printable 2-page `EXECUTIVE_REPORT.html` link in the top bar). Freeze strictly at issue time `t` (zero future data). Point to:
- The shaded violet **ChronosSteelNet v2 `[q10, q90]` non-crossing quantile fan** (16-channel multi-day memory + 4h rFFT spectral block, **89.5% holdout coverage**) rising through `102.02 kWh`.
- Live substation kVA & Power Factor badges and the **8-domain causal attribution bars** highlighting our physical discoveries: **EAF Tap-to-Tap Charging Dips** (42.4% of peaks follow a 15-minute negative-slope dip!), **Post-Break Cold-Furnace Arc Strikes**, and **Overtime-Saturday Campaign Carryover**.
- Click **Play live shift (4x)** to reveal the sustained 45-minute peak unfolding.

**1:00–1:35 · 100% Zero-Python Native RapidMiner E2E + 72-Feature Hybrid Suite (Section 2).**
Click the **Pure Zero-Python RapidMiner E2E** toggle in Section 2:
- **Zero-Python Compliance Proof:** `00_pure_rapidminer_end_to_end.rmp` ingests raw `Steel_industry_data.csv` directly inside RapidMiner AI Studio 2609.0.2, builds 14 causal time-series lags natively, trains H2O GBT & Parallel RF, and catches **13/20 holdout peaks (15.7% prec, 1.15 FA/day)** — beating Sudden-Rise with zero Python preprocessing!
- Toggle back to **Hybrid CHRONOS-STEEL v3:** 72 causal physics features + 5 executed RapidMiner families (Random Forest hitting `12/20 @ 20.7% prec`) + GPU `ChronosSteelNet v2` push Holdout PR-AUC to **`0.1974` (`+47.3%` relative vs Sudden-Rise)**, **Tier 1 Actionable to `11/20` (`22.5%` prec, `0.62 FA/day` — matching Sudden-Rise recall at HALF the false alerts!)**, **Tier 2 to `12/20` (`17.7%` prec)**, and **Tier 3 to `15/20` (`1.15 FA/day`)**.

**1:35–2:10 · Pooled 40-Peak Proof & Live Ratchet-Notch Tube-MPC Digital Twin (Sections 3 & 4).**
- **Pooled 40 OOS Peaks (245 Days):** **31/40 peaks caught (77.5%)** vs Sudden-Rise **20/40 (50%)** — Exact McNemar **`p = 0.0266`**, Pooled 245-day PR-AUC **`0.1214 vs 0.0322` (`3.77×`, `p < 0.0004`)**, **8/9 Murphy Dominance (100% across all industrial ratios $\eta \le 0.16$)**, and **`0` false alerts** during December holiday curtailment.
- Scroll to **Section 4 (Ratchet-Notch Tube-MPC + Valley-Only Payback Interlock + 120 kVAr Capacitor Twin):** Show how causal receding-horizon MILP prevents **15/20 sustained peaks (75%) at 80 kW flex** (`13/20` even at 40 kW, **`16/20 = 80%`** at 60 kW & 112 kW!), shaves **`−32.0 kW / −42.98 kVA`** consistently across every tier, eliminates **62.2%–62.3%** of active `PF < 90%` violations, shifts **747–757 kg CO₂** into valleys, with **`0.000000 kWh` net energy error**. Drag the **Live In-Browser What-If Sliders**!

**2:10–2:45 · Stress Verification, Honest Limitations & Plant Pilot (Sections 5–8).**
- Show **Section 8:** Under simultaneous **15% packet dropout + ±10% multi-sensor noise**, holdout recall stays **15/20** at Tier 3 and **11/20** at Tier 1 (**0% recall loss!**), verified by **15/15 automated `pytest` checks** (`delta = 0.0000000000` future-randomization proof).
- Close with scientific honesty: single-plant 2018 dataset without confidential tariff contracts, so we report exact physical kW, kVA, PF, and CO₂ reductions alongside a 3-phase Siemens Gridscale X / MindSphere shadow-to-closed-loop plant pilot.
