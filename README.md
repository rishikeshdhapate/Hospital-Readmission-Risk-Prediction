# Hospital Readmission Risk Prediction System

End-to-end machine learning system predicting **30-day hospital readmission risk** for diabetic inpatient encounters using the real, non-synthetic **UCI Diabetes 130-US Hospitals (1999–2008)** dataset (ID #296). Includes reproducible Phase 1 cleaning, domain feature engineering, strict patient-grouped cross-validation, calibrated LightGBM modeling, SHAP explainability, subgroup fairness auditing, an interactive Streamlit dashboard, executable notebooks, and automated tests.

## Project Structure
```text
hospital-readmission/
├── app/
│   ├── streamlit_app.py        # Multi-tab clinical & executive dashboard
│   └── components/
│       ├── charts.py           # Plotly gauges, SHAP, lift & cost-impact visuals
│       └── patient_form.py     # Interactive encounter scoring form + presets
├── data/
│   ├── raw/                    # diabetic_data.csv, IDs_mapping.csv (downloaded)
│   └── processed/              # cleaned_encounters.parquet, cleaning_report.json, test_scored.parquet, shap_importance.csv
├── models/
│   ├── readmission_pipeline.joblib  # Full sklearn Pipeline (FeatureEngineer + ColumnTransformer + LightGBM)
│   └── metrics.json                 # CV/test metrics, thresholds, cost impact, top SHAP drivers
├── notebooks/
│   ├── 01_eda.ipynb            # Phase 1 EDA & cleaning walkthrough
│   └── 02_modeling.ipynb       # CV benchmark, risk tiers, SHAP & fairness
├── reports/
│   ├── figures/                # Saved EDA, ROC/PR, calibration, lift, SHAP & fairness PNGs
│   ├── explainability_and_fairness.md  # Plain-English top-15 SHAP & subgroup disparity report
│   └── model_card.md           # Documentation, limitations, fairness & ethics
├── src/
│   ├── data_prep.py            # Download, IDs_mapping parser, Phase 1 cleaning & EDA plots
│   ├── features.py             # ICD-9 grouping, utilization, meds, labs & sklearn preprocessor
│   ├── calibration.py          # Platt/Isotonic calibration, ECE & cost-ratio threshold tables
│   ├── train.py                # Patient-grouped CV, PR-AUC tuning, calibration & artifact export
│   ├── evaluate.py             # Metrics, optimal thresholds, cost simulator & fairness audit
│   ├── explain.py              # SHAP TreeExplainer global & local explanations
│   └── predict.py              # Single/batch inference & intervention checklist
├── tests/
│   ├── test_calibration.py
│   ├── test_data_prep.py
│   ├── test_features.py
│   └── test_predict.py
├── requirements.txt
├── pytest.ini
└── README.md
```

## One-Command Setup & Run
```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1; pip install -r requirements.txt; streamlit run app/streamlit_app.py
```
*(Pre-trained model artifacts and the scored patient pool are included in `models/` and `data/processed/`. To rebuild from raw data, run the pipeline commands below.)*

## Run Pipeline End-to-End
```powershell
# 1. Download UCI #296 (if absent), clean data, log report, and generate EDA figures
python -m src.data_prep

# 2. Train baselines (incl. in-fold SMOTE), tune best model on PR-AUC, calibrate probabilities
python -m src.train

# 3. Compute SHAP global/local explanations & save plots
python -m src.explain

# 4. Run tests
pytest -v

# 5. Launch interactive Streamlit dashboard
streamlit run app/streamlit_app.py
```

*(If your network blocks automatic download from UCI, manually place `diabetic_data.csv` and `IDs_mapping.csv` inside `data/raw/` and run step 1.)*

## Key Findings

### Phase 1 Cleaning (`101,766 × 50` → `99,340 × 51`)
- Normalized `"?"` missing codes to `NaN` before auditing.
- Removed **2,423** terminal encounters (`discharge_disposition_id` ∈ `{11, 13, 14, 19, 20, 21}`, verified against `IDs_mapping.csv`) and **3** encounters with `Unknown/Invalid` gender.
- Dropped `weight` (96.86% missing), `encounter_id`, and zero-variance medication columns (`examide`, `citoglipton`).
- Kept `payer_code` (39.66% missing, **9.65 pp** rate spread) and `medical_specialty` (48.94% missing, **20.76 pp** rate spread) with explicit `"Unknown"` category.
- Preserved `patient_nbr` strictly for patient-grouped splitting (`69,987` unique patients, `16,341` repeat patients; **0 patient overlap** between train and test).
- Final binary target (`readmit_30d = 1` if `<30`): **`11.39%`** positive (`11,314` positive encounters).

### Full Model Comparison (Untouched Patient-Grouped Test Set: `19,773` Encounters)
*Accuracy is intentionally omitted as a headline metric due to the `11.4%` class imbalance.*

| Model | CV PR-AUC | CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Test Brier | Test ECE | Recall @ Top 10% | Recall @ Top 20% |
|---|---|---|---|---|---|---|---|---|
| `dummy_prior` | 0.1140 | 0.5000 ± 0.0000 | 0.5000 | 0.1135 | 0.1006 | 0.0005 | 0.1003 | 0.2126 |
| `logistic_regression` | 0.2113 | 0.6631 ± 0.0054 | 0.6732 | 0.2227 | 0.2242 | 0.3501 | 0.2304 | 0.3935 |
| `logistic_smote` *(in-fold)* | 0.2085 | 0.6570 ± 0.0052 | 0.6675 | 0.2202 | 0.1165 | 0.1325 | 0.2357 | 0.3797 |
| `random_forest` | 0.2158 | 0.6675 ± 0.0039 | 0.6768 | 0.2320 | 0.2056 | 0.3269 | 0.2304 | 0.3997 |
| `lightgbm` | 0.2306 | 0.6733 ± 0.0057 | 0.6807 | 0.2457 | 0.0948 | 0.0063 | 0.2567 | 0.4006 |
| `lightgbm_weighted` | 0.2266 | 0.6715 ± 0.0062 | 0.6816 | 0.2440 | 0.2065 | 0.3219 | 0.2553 | 0.4024 |
| `xgboost` | 0.2272 | 0.6732 ± 0.0054 | 0.6806 | 0.2409 | 0.0951 | 0.0048 | 0.2504 | 0.4042 |
| `xgboost_weighted` | 0.2276 | 0.6734 ± 0.0057 | 0.6815 | 0.2414 | 0.2163 | 0.3394 | 0.2478 | 0.4046 |
| **`lightgbm_tuned` (Selected)** | **0.2330** | **0.6750 ± 0.0055** | **0.6823** | **0.2484** | **0.0947** | **0.0055** | **0.2558** | **0.4046** |

### Visual Gallery
![ROC and PR Curves](reports/figures/eval_roc_pr_curves.png)
![Calibration and Confusion Matrix](reports/figures/eval_calibration_confusion.png)
![Cumulative Gains and Cost-Impact Curve](reports/figures/eval_gains_cost_curve.png)
![SHAP Beeswarm Summary](reports/figures/shap_beeswarm.png)
![Subgroup Fairness Distributions](reports/figures/fairness_risk_distributions.png)

### Modeling & Leakage Control (Untouched Patient-Grouped Test Set: `19,773` Encounters)
- **Strict Leakage Control:** `patient_nbr` appears across multiple encounters (`16,341` repeat patients). We split train/test via `GroupShuffleSplit` (80/20 on `patient_nbr`, **0 overlapping patients**) and run all CV, in-fold `SMOTE`, `RandomizedSearchCV`, and out-of-fold calibration inside `StratifiedGroupKFold(n_splits=5)` grouped by `patient_nbr` (**0 overlapping patients across every fold**). `patient_nbr` is never used as a model feature.
- **Best Model:** `lightgbm_tuned` — **CV PR-AUC `0.2330`**, **CV ROC-AUC `0.6750 ± 0.0055`**, **Test ROC-AUC `0.6823`**, **Test PR-AUC `0.2484`** (2.19× baseline `0.1135`), **Test Brier Score `0.0947`**, **Test ECE `0.0055`** (211 transformed features). Accuracy is intentionally not used as a headline metric due to the 11.4% class imbalance.
- **Calibration Check (OOF):** Uncalibrated `lightgbm_tuned` (`none`: OOF Brier `0.09584`, ECE `0.00189`) matched Platt `sigmoid` (`0.09585`, ECE `0.00171`) and beat `isotonic` (`0.09591`, ECE `0.00249`), confirming native log-loss LightGBM probabilities are already well-calibrated.
- **Prioritization Lift:**
  - Top **10%** highest-risk discharges capture **25.6%** of all 30-day readmissions (**2.56× lift**, 29.0% precision).
  - Top **15%** capture **33.6%** (**2.24× lift**, 25.5% precision; `p ≥ 0.1716`, closely matching the 5:1 FN:FP Bayes-optimal threshold `0.1667`).
  - Top **20%** capture **40.5%** (**2.02× lift**, 23.0% precision).
- **Top SHAP Risk Factors:** Prior inpatient visits (1y), discharge destination (Home vs. SNF/Rehab), inpatient share of prior visits, missing payer code (site proxy), total prior visits, number of diagnoses, primary circulatory diagnosis, age, active diabetes meds, medication count, and length of stay.
- **Illustrative ROI (Top 15% Targeted, Test Cohort):** `$1.79M` estimated net savings (`173%` ROI; `+$1.57M` vs. random outreach) assuming `$15,000` readmission cost, `$350` care bundle cost, and `25%` preventable share.
- **Subgroup Fairness Highlight:** Strong calibration across gender (`gap ≤ 0.0014`) and race; weaker discrimination in the oldest cohort (`[90-100)` AUC `0.5222`), documented transparently in [`reports/model_card.md`](reports/model_card.md).

## Dashboard Tabs (5-Tab Healthcare UI)
1. **Overview (Administrator View):** KPIs (`total discharges`, `% high-risk`, `expected readmissions avoided`, `estimated net cost savings`), adjustable cost-per-readmission & top-N% targeting controls, risk-tier distribution donut, observed readmission lift, probability distribution, ROI curve, and readmission rates by **age group, primary diagnosis group, discharge disposition, and length of stay**.
2. **High-Risk Patient List (Clinician View):** Sortable, filterable queue showing **Patient ID, Age, Primary Diagnosis, Discharge, Risk Score (%), Risk Tier, and Top 3 SHAP Risk Drivers** (precomputed for all 19,773 test encounters via LightGBM native TreeSHAP; also exported to `data/processed/scored_patients.csv`), with filters for tier, age, diagnosis, and discharge, a "show top N" slider, and CSV export.
3. **Patient Detail:** Pick any patient from the held-out pool to inspect their **risk gauge**, interactive **Plotly SHAP waterfall**, clinical history summary, and **rule-based recommended discharge actions** (e.g., High risk + home + prior inpatient → 48-hr follow-up call; High risk + med changes → pharmacist med review; Medium risk → discharge instructions & 7-day check-in).
4. **Model Insights:** CV/test comparison table, PR-AUC tuning summary, Platt/Isotonic calibration table, **interactive threshold/cost-ratio slider updating a live confusion matrix heatmap**, ROC/PR/calibration/gains/SHAP plots, subgroup fairness table, predicted-risk distribution box plot, and expandable cleaning funnel / model card / Phase 4 report.
5. **What-If Tool:** Load the currently selected patient or a clinical preset, modify inputs live, and compare the simulated risk score, delta vs. baseline, SHAP waterfall, and updated care recommendations.
