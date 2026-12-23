# IEDC Summit 2026 — Data Science Contest Submission Checklist (v5 FINAL)

- **Deadline:** **31/12/2026** (submit before 11:59 PM IST)
- **Rules Source:** `3EB09BBF256F4CB98B3599-Detailed_Submission_Instructions___DS_Contest_IEDC_Summit_pdf_20261222_180928_0000.pdf`

---

## Google Form Fields (Copy-Paste Ready)

| Form Field | Value to Enter |
|---|---|
| **Name** | `Balaharish Saravanan` |
| **College** | `Sri Sai Ram Institute of Technology` |
| **Educational Mail ID** | *(Enter your `@sairamtap.edu.in` college email ID)* |
| **Phone Number** | *(Enter your phone number)* |
| **Project Title** | `CHRONOS-STEEL v5: Penta-Paradigm Peak-Load, Power-Factor & Carbon Digital Twin with Causal HMM, Conformal Risk Control & IEEE 1547 4-Quad Control` |
| **LinkedIn URL** | *(Enter your LinkedIn profile URL)* |
| **Drive Link – Folder Upload** | Upload **`IEDC_Balaharish_Saravanan.zip`** to a Google Drive folder → set **Share → Anyone with the link → Viewer** → paste link! |
| **YouTube Video Link** | Upload **`results/IEDC_Summit_2026_Demo_Video.mp4`** to YouTube as **Public** or **Unlisted** (14 chapters, duration verified strictly inside **5–15 min**!) → paste link! |

---

## Mandatory Deliverable Verification

- [x] **ZIP exact naming rule (`IEDC_name.zip`):** `IEDC_Balaharish_Saravanan.zip`
- [x] **Editable PowerPoint (`.pptx`) inside ZIP:** `CHRONOS_STEEL_v5_IEDC_Summit_2026.pptx` (20 slides, native editable text/tables + 12 crisp 300-DPI charts)
- [x] **Real Dataset inside ZIP:** `data/Steel_industry_data.csv` (35,040 intervals, UCI Gwangyang Steel Facility, CC BY 4.0)
- [x] **RapidMiner `.rmp` workflows inside ZIP:** All **10 executed `.rmp` files** including:
  - `rapidminer/native_suite/00_pure_rapidminer_end_to_end.rmp` (100% Zero-Python E2E!)
  - `rapidminer/native_suite/01_native_prep_and_audit.rmp`
  - `rapidminer/native_suite/02_native_multi_family_automodel.rmp`
  - `rapidminer/native_suite/03_native_ensemble_scoring.rmp`
  - `rapidminer/native_suite/04_v4_master_automl_pipeline.rmp` (Feature weights + tuned RF/GBT + AUC)
  - `rapidminer/native_suite/05_v5_unsupervised_regime_anomaly.rmp` (**NEW v5:** Full 35,040-row `k_means` k=5 + 80 distance anomalies)
  - `rapidminer/walk_forward_64/walk_forward_64.rmp` (24 monthly branches)
  - `rapidminer/advanced_peak_warning.rmp`, `rapidminer/peak_warning.rmp`, `rapidminer/lead_time/lead_time.rmp`
- [x] **Additional Execution Files inside ZIP:** Full Python/CUDA/SciPy source code, 341 KB TorchScript edge artifact (`results/furnace_ssm_v5_edge.ts`), JSON evaluation proofs, offline `results/command_center.html` (with v5 Research Suite), printable `results/EXECUTIVE_REPORT.html`, and 28-test automated `pytest` suite.
- [x] **YouTube Demo Video Duration (STRICTLY 5–15 mins):** `results/IEDC_Summit_2026_Demo_Video.mp4` (verified `assert 300 <= duration <= 900`!).
- [x] **GitHub Repository:** https://github.com/balax-24/chronos-steel-siemens-dataquest-2026
