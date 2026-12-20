# Model Card — Hospital 30-Day Readmission Risk Predictor

## 1. Model Details
- **Model Name:** `lightgbm_tuned` (Gradient Boosted Decision Trees tuned via `RandomizedSearchCV` on PR-AUC, wrapped in `CalibratedReadmissionModel`)
- **Artifact:** `models/readmission_pipeline.joblib`
- **Features:** 211 transformed features produced from 40 engineered numeric features and 26 categorical features (including `admission_source_group` and explicit `"Not measured"` lab categories; `OneHotEncoder(min_frequency=200)` and median imputation).
- **Prediction Task:** Binary probability of unplanned/all-cause inpatient readmission within **30 days** of discharge (`readmit_30d = 1` if `readmitted == '<30'`, else `0`).
- **Validation Strategy:** Strict patient-grouped split (`GroupShuffleSplit` 80/20 on `patient_nbr`, **0 overlapping patients**) with 5-fold `StratifiedGroupKFold` cross-validation inside the training set (**0 overlapping patients across every fold**).
- **Probability Calibration:** Out-of-fold comparison of `none` (OOF Brier `0.09584`, ECE `0.00189`), Platt `sigmoid` (OOF Brier `0.09585`, ECE `0.00171`), and `isotonic` (OOF Brier `0.09591`, ECE `0.00249`). Selected `none` (lowest OOF Brier; already calibrated with Test ECE `0.00554`).

## 2. Intended Use & Users
- **Intended Use:** Decision-support triage tool to help inpatient care-management teams, discharge planners, and hospital administrators prioritize limited Transitional Care Management (TCM) resources (48-hr calls, pharmacist reconciliation, home health, early PCP/endocrinology follow-up) toward the highest-risk diabetic discharges.
- **Out-of-Scope / Misuse:** Not intended for autonomous diagnosis, clinical discharge refusal, insurance underwriting, or punitive provider scoring.

## 3. Dataset & Cleaning Summary
- **Source:** *Diabetes 130-US Hospitals for Years 1999–2008*, UCI ML Repository #296 (real, non-synthetic EHR-derived encounter records; Strack et al., 2014).
- **Raw Dataset:** `101,766` encounters × `50` columns. Missing values coded as `"?"`.
- **Target (`readmitted`):** `NO` (`54,864`), `>30` (`35,545`), `<30` (`11,357` — 11.16% raw).
- **Cleaning Funnel (`data/processed/cleaning_report.json`):**
  1. Remove terminal encounters (`discharge_disposition_id` ∈ `{11, 13, 14, 19, 20, 21}`, verified against `IDs_mapping.csv`): removed **2,423** (`101,766 → 99,343`).
  2. Remove invalid/unknown `gender` (`Unknown/Invalid`): removed **3** (`99,343 → 99,340`).
  3. Drop `weight` (96.86% missing), `encounter_id` (unique ID), and zero-variance drugs (`examide`, `citoglipton`).
  4. Retain `payer_code` (39.66% missing, **9.65 pp** rate spread) and `medical_specialty` (48.94% missing, **20.76 pp** rate spread) with explicit `"Unknown"` category; fill missing `race`/`diag_1–3` with `"Unknown"` and missing `A1Cresult`/`max_glu_serum` with `"None"`.
  5. Map `age` bins (`[0-10)` … `[90-100)`) to ordinal `age_midpoint` (`5` … `95`) while retaining the original `age` bin.
  6. Retain `patient_nbr` strictly for patient-grouped splitting; excluded from all model features.
- **Final Cleaned Cohort:** **`99,340`** encounters across **`69,987`** unique patients (`16,341` repeat patients; max `40` encounters/patient). Positive rate: **`11.39%`** (`11,314` positive, `88,026` negative).

## 4. Model Comparison (5-Fold StratifiedGroupKFold & Untouched Test Set)
Headline metrics emphasize **PR-AUC**, **ROC-AUC**, **Brier score**, **ECE**, and **Top-K% recall/precision/lift** (accuracy is intentionally omitted due to the 11.4% positive class imbalance).

| Model | CV PR-AUC | CV ROC-AUC | CV Brier | Test ROC-AUC | Test PR-AUC | Test Brier | Test ECE | Recall @ Top 10% | Recall @ Top 20% |
|---|---|---|---|---|---|---|---|---|---|
| `dummy_prior` | 0.1140 | 0.5000 ± 0.0000 | 0.1010 | 0.5000 | 0.1135 | 0.1006 | 0.0005 | 0.1003 | 0.2126 |
| `logistic_regression` | 0.2113 | 0.6631 ± 0.0054 | 0.2261 | 0.6732 | 0.2227 | 0.2242 | 0.3501 | 0.2304 | 0.3935 |
| `logistic_smote` *(in-fold)* | 0.2085 | 0.6570 ± 0.0052 | 0.1181 | 0.6675 | 0.2202 | 0.1165 | 0.1325 | 0.2357 | 0.3797 |
| `random_forest` | 0.2158 | 0.6675 ± 0.0039 | 0.2056 | 0.6768 | 0.2320 | 0.2056 | 0.3269 | 0.2304 | 0.3997 |
| `lightgbm` | 0.2306 | 0.6733 ± 0.0057 | 0.0960 | 0.6807 | 0.2457 | 0.0948 | 0.0063 | 0.2567 | 0.4006 |
| `lightgbm_weighted` | 0.2266 | 0.6715 ± 0.0062 | 0.2061 | 0.6816 | 0.2440 | 0.2065 | 0.3219 | 0.2553 | 0.4024 |
| `xgboost` | 0.2272 | 0.6732 ± 0.0054 | 0.0961 | 0.6806 | 0.2409 | 0.0951 | 0.0048 | 0.2504 | 0.4042 |
| `xgboost_weighted` | 0.2276 | 0.6734 ± 0.0057 | 0.2174 | 0.6815 | 0.2414 | 0.2163 | 0.3394 | 0.2478 | 0.4046 |
| **`lightgbm_tuned` (Selected)** | **0.2330** | **0.6750 ± 0.0055** | **0.0958** | **0.6823** | **0.2484** | **0.0947** | **0.0055** | **0.2558** | **0.4046** |

### PR-AUC Hyperparameter Tuning (`RandomizedSearchCV`, 18 candidates × 5 grouped folds)
- Best CV PR-AUC: **`0.2330`** (`learning_rate=0.0287`, `n_estimators=537`, `max_depth=5`, `num_leaves=47`, `min_child_samples=48`, `colsample_bytree=0.6734`, `subsample=0.9329`, `reg_alpha=1.0394`, `reg_lambda=3.7009`).

### Probability Calibration Comparison (`lightgbm_tuned`)
| Method | OOF Brier | OOF ECE | Test Brier | Test ECE | Test ROC-AUC | Test PR-AUC |
|---|---|---|---|---|---|---|
| **`none` (Selected)** | **0.09584** | 0.00189 | 0.09471 | 0.00554 | 0.6823 | 0.2484 |
| `sigmoid` (Platt) | 0.09585 | **0.00171** | 0.09470 | 0.00534 | 0.6823 | 0.2484 |
| `isotonic` | 0.09591 | 0.00249 | **0.09466** | **0.00477** | 0.6825 | 0.2410 |

### Operational Thresholds & Justification (`lightgbm_tuned`)
- **High-Risk Tier** (Top 15% capacity, `p ≥ 0.1716`): Precision `25.5%`, Recall `33.6%`, Specificity `87.4%`, F1 `0.290`, Lift `2.24×` (TP=`755`, FP=`2,210`, FN=`1,489`, TN=`15,319`). Matches a realistic transitional-care staffing budget while closely aligning with the **5:1 FN:FP Bayes-optimal threshold** (`t* = 0.1667`).
- **Top 10%:** Recall `25.6%`, Precision `29.0%`, Lift `2.56×`. **Top 20%:** Recall `40.5%`, Precision `23.0%`, Lift `2.02×`.
- **Recall ≥ 50% Cutoff** (`p ≥ 0.1309`): flags `27.9%` of discharges, Recall `50.9%`, Precision `20.7%`, F1 `0.294`.
- **Youden Cutoff** (`p ≥ 0.1259`): flags `30.1%`, Recall `53.2%`, Precision `20.1%`, F1 `0.291`.
- **Cost Ratio 10:1 (`FN:FP`, `t* = 0.0909`):** flags `53.0%`, Recall `74.1%`, Precision `15.9%`.
- **Medium-Risk Tier:** `0.1090 ≤ p < 0.1716` | **Low-Risk Tier:** `p < 0.1090`.

### Illustrative Financial Impact (Held-Out Test Cohort, Top 15% Targeted)
Assuming `$15,000` average readmission cost, `$350` care-bundle cost per targeted patient, and `25%` preventable share:
- **Patients Targeted:** `2,966` (`755` actual readmissions reached)
- **Estimated Prevented Readmissions:** `188.75`
- **Net Savings:** **`$1,793,150`** (**173% ROI**; `+$1,568,979` over random outreach).
*(Assumptions are illustrative and adjustable live in the Streamlit Cost-Impact Simulator.)*

## 5. Top Global Risk Drivers (SHAP, n = 2,000 Test Encounters)
1. **Prior Inpatient Visits (1y)** (`mean |SHAP| = 0.115`) — strongest predictor; ≥5 prior visits raises observed readmission rate from ~8.5% to ~37%.
2. **Discharge: Home** (`0.104`) — protective vs. facility transfer.
3. **Inpatient Share of Prior Visits** (`0.099`).
4. **Discharge: SNF/Rehab/LTC** (`0.072`) & **Discharge ID: 22 (Rehab)** (`0.029`).
5. **Payer Code: Unknown** (`0.060`) — missingness acts as a hospital-site/documentation proxy (monitor carefully in external deployments).
6. **Total Prior Visits (1y)** (`0.059`).
7. **Number of Diagnoses** (`0.055`) — comorbidity burden.
8. **Primary Diagnosis: Circulatory** (`0.050`).
9. **Age (midpoint)** (`0.040`), **Active Diabetes Meds** (`0.039`), **Number of Medications** (`0.036`), **Length of Stay (days)** (`0.033`).

## 6. Subgroup Fairness Audit (`data/processed/subgroup_fairness.csv`)
- **Gender:** Nearly identical calibration (`Female` gap `-0.0000`, AUC `0.6897`; `Male` gap `-0.0014`, AUC `0.6736`).
- **Race:** `Caucasian` AUC `0.6808` (gap `-0.0033`), `AfricanAmerican` AUC `0.6754` (gap `+0.0047`), `Hispanic` AUC `0.7870` (`n=398`), `Asian` AUC `0.7179` (`n=116`), `Unknown` AUC `0.6428` (`n=447`).
- **Age:** Strong discrimination in `[20-30)` (`AUC=0.8567`), `[50-60)` (`0.7328`), and `[70-80)` (`0.6804`), **but markedly weaker in `[80-90)` (`AUC=0.6200`) and `[90-100)` (`AUC=0.5222`, `n=547`)**. Older patients have high competing risks and unmeasured frailty/social-support factors not captured in EHR claims.

## 7. Limitations & Ethical Considerations
- **Historical & Narrow Cohort (1999–2008, Diabetic Encounters Only):** Records come from inpatient diabetic encounters between 1999 and 2008. Clinical guidelines, diabetes therapies (e.g., SGLT2i/GLP-1RA), diagnosis coding (ICD-9 → ICD-10), and hospital payment incentives (HRRP) have changed substantially. **This model is NOT generalisable to non-diabetic patients, all hospital populations, or current clinical practice** without retraining and prospective local recalibration.
- **Decision Support, Not a Diagnostic Tool:** Risk scores are statistical estimates intended solely to help care-management teams prioritize follow-up outreach. Final clinical decisions must remain with qualified clinicians; the model must never be used to deny care, delay discharge, set insurance rates, or penalize providers.
- **Unmeasured Confounders:** No social determinants of health (housing, food insecurity, caregiver support, transportation), medication adherence, discharge lab trajectories, or vital signs.
- **Site/Documentation Proxies:** `payer_code_Unknown`, `race_Unknown`, and `discharge_disposition_id=18 (NULL)` carry signal partly reflecting hospital-level missingness patterns and must be audited before external deployment.
- **Subgroup Disparities & Privacy:** Near-random ranking in the `[90-100)` age group (`AUC = 0.522`) requires pairing with geriatric frailty screening; any real-world deployment must enforce HIPAA/de-identification controls and monitor subgroup calibration quarterly.
- **Planned vs. Unplanned Readmissions:** The UCI dataset does not distinguish planned from unplanned readmissions.
- **No Synthetic Data:** All metrics, figures, and dashboard cohorts are derived exclusively from real UCI #296 encounter records.
