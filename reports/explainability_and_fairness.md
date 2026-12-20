# Phase 4 — Explainability, Risk Factors & Fairness Report

**Model:** `lightgbm_tuned` (`models/readmission_pipeline.joblib`)  
**SHAP Sample:** `2,000` held-out test encounters (`211` transformed features; `TreeExplainer`)  
**Fairness Cohort:** `19,773` untouched held-out test encounters (`13,998` unique patients, 0 overlap with training)  
**High-Risk Cutoff:** `p ≥ 0.1716` (top 15% highest-risk discharges)

---

## 1. Global Top 15 Risk Factors & Plain-English Interpretations

Figures: `reports/figures/shap_beeswarm.png`, `reports/figures/shap_importance_bar.png`, `reports/figures/shap_dependence_top4.png`.  
Data: `data/processed/shap_importance.csv`.

| Rank | Feature | Mean \|SHAP\| | Direction | Plain-English Clinical Interpretation |
|---|---|---|---|---|
| 1 | **Prior Inpatient Visits (1y)** | `0.1147` | ↑ Higher = much higher risk | The single strongest predictor. Patients hospitalized multiple times in the past year have unstable chronic illness, unresolved clinical issues, or social/access barriers; observed 30-day readmission rises from ~8.5% (0 visits) to ~37% (5+ visits). |
| 2 | **Discharge: Home** | `0.1038` | ↑ Home = lower risk (protective) | Routine discharge straight home signals better baseline functional status and clinical stability than transfer to another facility or home health. |
| 3 | **Inpatient Share of Prior Visits** | `0.0985` | ↑ Higher share = higher risk | Captures *acuity* of healthcare utilization: patients whose prior touchpoints are mostly inpatient stays (rather than planned outpatient visits) are far more likely to bounce back within 30 days. |
| 4 | **Discharge: SNF/Rehab/LTC** | `0.0720` | ↑ Transfer = higher risk | Discharging to a Skilled Nursing Facility, rehab, or long-term care marks frailty, high medical complexity, and vulnerable care-handoff transitions. |
| 5 | **Payer Code: Unknown** | `0.0600` | ↑ Missing = higher risk *(proxy)* | Likely reflects **hospital-site or documentation differences** rather than a direct biological cause (some sites omit payer codes systematically). Treat as a monitoring flag during external deployment. |
| 6 | **Total Prior Visits (1y)** | `0.0585` | ↑ More visits = higher risk | Combined outpatient + ED + inpatient utilization measures overall disease burden and frequent healthcare reliance. |
| 7 | **Number of Diagnoses** | `0.0546` | ↑ More diagnoses = higher risk | Direct marker of multimorbidity; managing competing conditions alongside diabetes raises risk of post-discharge decompensation. |
| 8 | **Primary Diagnosis: Circulatory** | `0.0503` | ↑ Circulatory dx = higher risk | Heart failure, ischemic heart disease, and arrhythmias frequently destabilize after discharge and carry elevated 30-day readmission rates. |
| 9 | **Age (midpoint yrs)** | `0.0400` | ↑ Older = modestly higher risk | Overall risk trends upward with age due to reduced physiological reserve and comorbidity (with a distinct young-adult peak in `[20-30)` driven by recurrent admissions). |
| 10 | **Active Diabetes Meds** | `0.0386` | ↑ More active meds = mixed/higher | Reflects treatment intensity and diabetes severity; polypharmacy increases regimen errors and hypoglycemia/hyperglycemia risk. |
| 11 | **Number of Medications** | `0.0363` | ↑ High count = higher risk | Broad polypharmacy increases adverse drug events, drug-drug interactions, and cost/adherence barriers after discharge. |
| 12 | **Length of Stay (days)** | `0.0332` | ↑ Longer stay = higher risk | Extended hospitalization indicates slower recovery, acute complications, or complex discharge planning — all linked to early return. |
| 13 | **Discharge ID: 1 (Routine Home)** | `0.0305` | ↑ Routine home = lower risk | Granular confirmation of the protective effect of standard home discharge compared with specialized/non-routine dispositions. |
| 14 | **Discharge ID: 22 (Rehab Facility)** | `0.0286` | ↑ Rehab = notably higher risk | Patients transferred to inpatient rehabilitation facilities show the highest observed readmission rate (~27.5%) among the top 6 discharge destinations. |
| 15 | **Procedures per Day** | `0.0269` | ↓ Higher rate = slightly lower risk | Short stays with scheduled/focused procedures (often elective surgical admissions) tend to carry lower unplanned medical readmission risk than long, low-procedure medical stays. |

---

## 2. Local (Patient-Level) Explanations
- **Static examples:**
  - High-risk patient waterfall: `reports/figures/shap_waterfall_high_risk.png`
  - Low-risk patient waterfall: `reports/figures/shap_waterfall_low_risk.png`
- **Live per-patient SHAP waterfall:** In the Streamlit dashboard (**Tab 2: Patient Risk Calculator**), every individual patient prediction renders an interactive **Plotly SHAP Waterfall** showing:
  1. Expected baseline log-odds across the cohort,
  2. Exact positive (risk-increasing, crimson) and negative (risk-decreasing, teal) contributions of the top 8 drivers,
  3. Residual contribution of remaining features, and
  4. Final predicted probability, paired with tailored transition-of-care recommendations.
- **Programmatic API:** `src.explain.explain_single_row(pipe, X_row, top_n=10)` and `src.predict.predict_readmission_risk(encounter, include_shap=True)`.

---

## 3. Subgroup Fairness & Predicted-Risk Distribution Audit

Figures: `reports/figures/fairness_risk_distributions.png` (2×3 distributions + error rates across Gender, Race, and Age).  
Data: `data/processed/subgroup_fairness.csv`.

### A. Gender (Tight Parity)
| Group | n | Obs. Rate | Mean Pred | Median | p90 | Flagged | ROC-AUC | Recall | FPR | Cal. Gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Female | 10,726 | 11.45% | 11.44% | 9.69% | 19.95% | 15.4% | 0.6897 | 34.9% | 12.9% | -0.0000 |
| Male | 9,047 | 11.23% | 11.09% | 9.25% | 19.52% | 14.5% | 0.6736 | 32.2% | 12.3% | -0.0014 |

**Assessment:** Near-perfect calibration and nearly identical predicted-risk distributions (`median` gap `0.44 pp`, `flagged rate` gap `0.9 pp`, `FPR` gap `0.6 pp`). Slight AUC edge for Female encounters (`+0.016`).

### B. Race (Close Parity for Largest Groups; Mild Over-Prediction in Smaller/Unknown Groups)
| Group | n | Obs. Rate | Mean Pred | Median | p90 | Flagged | ROC-AUC | Recall | FPR | Cal. Gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AfricanAmerican | 3,697 | 10.79% | 11.26% | 9.39% | 20.07% | 15.9% | 0.6754 | 32.8% | 13.8% | +0.0047 |
| Asian | 116 | 8.62% | 9.82% | 8.37% | 17.50% | 12.1% | 0.7179 | 20.0% | 11.3% | +0.0120 |
| Caucasian | 14,813 | 11.72% | 11.39% | 9.58% | 19.80% | 15.1% | 0.6808 | 34.1% | 12.5% | -0.0033 |
| Hispanic | 398 | 9.05% | 10.73% | 8.48% | 19.48% | 14.3% | 0.7870 | 41.7% | 11.6% | +0.0169 |
| Other | 302 | 10.26% | 9.89% | 8.08% | 17.51% | 10.6% | 0.6933 | 32.3% | 8.1% | -0.0037 |
| Unknown | 447 | 7.16% | 9.55% | 7.96% | 16.53% | 8.7% | 0.6428 | 15.6% | 8.2% | +0.0239 |

**Key Disparities Observed:**
- **`AfricanAmerican` vs. `Caucasian`:** Nearly identical predicted-risk distributions (`median 9.39%` vs. `9.58%`, `p90 20.07%` vs. `19.80%`), flagged rates (`15.9%` vs. `15.1%`), ROC-AUC (`0.675` vs. `0.681`), and recall (`32.8%` vs. `34.1%`). Slight `FPR` gap (`13.8%` vs. `12.5%`, `+1.3 pp`).
- **`Unknown` Race:** Largest **over-prediction gap (`+2.39 pp`)**, lowest ROC-AUC (`0.643`), and lowest recall (`15.6%`). Because missing race likely correlates with hospital documentation workflows, site-level auditing is recommended.
- **`Hispanic` (`n=398`) & `Asian` (`n=116`):** Modest positive calibration gaps (`+1.69 pp`, `+1.20 pp`) — note smaller sample sizes result in wider confidence intervals (only 10 positive Asian encounters, explaining the noisy `20.0%` recall).

### C. Age (Largest Performance & Distribution Disparity)
| Group | n | Obs. Rate | Mean Pred | Median | p90 | Flagged | ROC-AUC | Recall | FPR | Cal. Gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `[10-20)` | 137 | 5.84% | 5.64% | 4.06% | 10.87% | 3.6% | 0.6938 | 0.0% | 3.9% | -0.0020 |
| `[20-30)` | 369 | 16.26% | 14.96% | 8.69% | 37.20% | 29.3% | 0.8567 | 78.3% | 19.7% | -0.0130 |
| `[30-40)` | 757 | 11.49% | 10.57% | 7.43% | 21.67% | 16.5% | 0.7194 | 40.2% | 13.4% | -0.0093 |
| `[40-50)` | 1,909 | 9.59% | 9.87% | 7.57% | 19.02% | 12.5% | 0.6724 | 29.5% | 10.7% | +0.0028 |
| `[50-60)` | 3,467 | 10.87% | 9.82% | 7.45% | 18.11% | 11.5% | 0.7328 | 35.3% | 8.6% | -0.0106 |
| `[60-70)` | 4,356 | 11.57% | 11.21% | 9.26% | 19.52% | 14.5% | 0.6671 | 33.1% | 12.0% | -0.0036 |
| `[70-80)` | 4,921 | 11.30% | 12.09% | 10.35% | 20.48% | 17.4% | 0.6804 | 35.1% | 15.2% | +0.0079 |
| `[80-90)` | 3,284 | 12.15% | 12.42% | 11.11% | 19.64% | 16.2% | 0.6200 | 27.8% | 14.6% | +0.0028 |
| `[90-100)` | 547 | 12.43% | 12.25% | 11.26% | 18.05% | 12.6% | 0.5222 | 19.1% | 11.7% | -0.0018 |

**Key Disparities Observed:**
- **Bimodal Risk in `[20-30)`:** Highest observed readmission rate (`16.3%`) yet a low `median` (`8.7%`) paired with an extreme `90th percentile` (`37.2%`) — indicating a smaller subset of high-frequency young-adult readmissions (e.g., severe glycemic instability or access barriers) driving strong ranking (`AUC = 0.857`, `Recall = 78.3%`, `FPR = 19.7%`).
- **Severe Compression in `[80-90)` & `[90-100)`:** Although **calibration remains accurate** (`gap = -0.0018` in `[90-100)`), predicted scores cluster tightly (`IQR = 8.8%–14.1%`, `p90 = 18.1%`), yielding **near-random ranking in `[90-100)` (`AUC = 0.522`, `Recall = 19.1%`)**. Geriatric readmissions are heavily driven by unmeasured frailty, cognitive status, caregiver availability, and competing mortality risks not present in structured EHR counts.
- **Zero Recall in `[10-20)` at the Global Cutoff:** Only `8` positive encounters exist; `p90` is `10.9%`, so the global `17.2%` cutoff flags only `3.6%` and misses all `8`. Pediatric/adolescent cohorts require dedicated age-specific workflows rather than an adult global cutoff.

### Recommended Mitigations
1. **Do not rely solely on the global model score for patients aged 80+** — combine with geriatric frailty, delirium, and caregiver-support screening.
2. **Use separate pediatric/young-adult protocols** (`[10-20)` and `[20-30)`).
3. **Audit site-level missingness proxies** (`payer_code_Unknown`, `race_Unknown`) before deploying to any new hospital system.
4. **Track subgroup calibration & recall quarterly** post-deployment; trigger recalibration if calibration gap exceeds `±2 pp`.
