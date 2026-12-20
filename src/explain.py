"""SHAP global & local explainability module for the trained readmission pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.data_prep import CLEANED_FILE, GROUP_COL, PROCESSED_DIR, RAW_TARGET_COL, TARGET_COL

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
PIPELINE_PATH = MODELS_DIR / "readmission_pipeline.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"
SPLIT_INDICES_PATH = PROCESSED_DIR / "split_indices.npz"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
SHAP_IMPORTANCE_PATH = PROCESSED_DIR / "shap_importance.csv"


def _extract_shap_values(explainer: shap.TreeExplainer, X_mat: np.ndarray) -> np.ndarray:
    """Return 2D SHAP array (n_samples, n_features) for the positive class across SHAP/sklearn versions."""
    sv = explainer.shap_values(X_mat)
    if isinstance(sv, list):
        return np.asarray(sv[1], dtype=float)
    sv_arr = np.asarray(sv, dtype=float)
    if sv_arr.ndim == 3:
        return sv_arr[:, :, 1]
    return sv_arr


def _extract_expected_value(explainer: shap.TreeExplainer) -> float:
    ev = explainer.expected_value
    if isinstance(ev, (list, np.ndarray)):
        ev_arr = np.asarray(ev, dtype=float).ravel()
        return float(ev_arr[1] if len(ev_arr) > 1 else ev_arr[0])
    return float(ev)


def prettify_feature_name(name: str) -> str:
    """Human-friendly label for transformed pipeline features."""
    replacements = {
        "number_inpatient": "Prior Inpatient Visits (1y)",
        "log_number_inpatient": "Prior Inpatient Visits (log)",
        "total_prior_visits": "Total Prior Visits (1y)",
        "log_total_prior_visits": "Total Prior Visits (log)",
        "inpatient_visit_ratio": "Inpatient Share of Prior Visits",
        "emergency_visit_ratio": "ED Share of Prior Visits",
        "has_prior_inpatient": "Any Prior Inpatient Visit",
        "multiple_prior_inpatient": "2+ Prior Inpatient Visits",
        "number_emergency": "Prior ED Visits (1y)",
        "number_outpatient": "Prior Outpatient Visits (1y)",
        "time_in_hospital": "Length of Stay (days)",
        "number_diagnoses": "Number of Diagnoses",
        "num_medications": "Number of Medications",
        "num_lab_procedures": "Lab Procedures Count",
        "num_procedures": "Non-Lab Procedures Count",
        "meds_per_day": "Medications per Day",
        "labs_per_day": "Lab Procedures per Day",
        "procs_per_day": "Procedures per Day",
        "diag_per_day": "Diagnoses per Day",
        "total_clinical_intensity": "Clinical Intensity Score",
        "age_midpoint": "Age (midpoint yrs)",
        "n_diabetes_meds_active": "Active Diabetes Meds",
        "n_diabetes_meds_changed": "Diabetes Meds Adjusted",
        "n_diabetes_meds_up": "Diabetes Meds Increased",
        "n_diabetes_meds_down": "Diabetes Meds Decreased",
        "insulin_active": "On Insulin",
        "insulin_adjusted": "Insulin Dose Adjusted",
        "n_oral_diabetes_meds": "Oral Diabetes Meds",
        "med_change_flag": "Any Med Changed",
        "diabetes_med_flag": "On Any Diabetes Med",
        "a1c_tested": "HbA1c Tested",
        "a1c_high": "HbA1c > 7%",
        "glu_tested": "Glucose Serum Tested",
        "glu_high": "Glucose > 200",
        "discharge_group_Home": "Discharge: Home",
        "discharge_group_HomeHealth": "Discharge: Home Health",
        "discharge_group_SNF_Rehab_LTC": "Discharge: SNF/Rehab/LTC",
        "discharge_group_LeftAMA": "Discharge: Left AMA",
        "discharge_group_ShortTermHospital_Transfer": "Discharge: Short-Term Transfer",
    }
    if name in replacements:
        return replacements[name]
    if name.startswith("discharge_disposition_id_cat_"):
        return f"Discharge ID: {name.split('_')[-1]}"
    if name.startswith("admission_source_id_cat_"):
        return f"Admission Source ID: {name.split('_')[-1]}"
    if name.startswith("admission_type_id_cat_"):
        return f"Admission Type ID: {name.split('_')[-1]}"
    return name.replace("_", " ").title()


def explain_single_row(pipe: Any, X_row: pd.DataFrame, top_n: int = 10) -> tuple[float, pd.DataFrame]:
    """Compute local SHAP log-odds contributions for a single encounter DataFrame."""
    fe = pipe.named_steps["fe"]
    pre = pipe.named_steps["pre"]
    clf = pipe.named_steps["clf"]

    X_eng = fe.transform(X_row)
    X_mat = pre.transform(X_eng)
    feat_names = list(pre.get_feature_names_out())

    explainer = shap.TreeExplainer(clf)
    sv = _extract_shap_values(explainer, X_mat)[0]
    base_val = _extract_expected_value(explainer)

    contrib_df = pd.DataFrame(
        {
            "feature": feat_names,
            "label": [prettify_feature_name(f) for f in feat_names],
            "value": X_mat[0],
            "shap_value": sv,
            "abs_shap": np.abs(sv),
        }
    )
    contrib_df = contrib_df.sort_values("abs_shap", ascending=False).head(top_n).reset_index(drop=True)
    return base_val, contrib_df


def run_global_explainability(
    sample_size: int = 2000,
    random_state: int = 42,
    figures_dir: Path = FIGURES_DIR,
) -> pd.DataFrame:
    """Generate global SHAP summary bar, beeswarm, dependence, and local waterfall plots."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    pipe = joblib.load(PIPELINE_PATH)
    df = pd.read_parquet(CLEANED_FILE)
    splits = np.load(SPLIT_INDICES_PATH)
    test_idx = splits["test_idx"]

    drop_cols = [c for c in (TARGET_COL, RAW_TARGET_COL, GROUP_COL, "admission_type_desc", "discharge_disposition_desc", "admission_source_desc") if c in df.columns]
    df_test = df.iloc[test_idx].reset_index(drop=True)
    X_test = df_test.drop(columns=drop_cols)
    y_test = df_test[TARGET_COL].to_numpy()

    rng = np.random.default_rng(random_state)
    n_sample = min(sample_size, len(X_test))
    idx = rng.choice(len(X_test), size=n_sample, replace=False)
    X_sub = X_test.iloc[idx].reset_index(drop=True)
    y_sub = y_test[idx]

    fe = pipe.named_steps["fe"]
    pre = pipe.named_steps["pre"]
    clf = pipe.named_steps["clf"]

    X_eng = fe.transform(X_sub)
    X_mat = pre.transform(X_eng)
    feat_names = list(pre.get_feature_names_out())
    pretty_names = [prettify_feature_name(f) for f in feat_names]
    probs_sub = clf.predict_proba(X_mat)[:, 1]

    print(f"Computing TreeExplainer SHAP values on {n_sample:,} held-out test encounters ({len(feat_names)} features)...")
    explainer = shap.TreeExplainer(clf)
    sv = _extract_shap_values(explainer, X_mat)
    base_val = _extract_expected_value(explainer)

    mean_abs = np.abs(sv).mean(axis=0)
    importance_df = pd.DataFrame(
        {
            "feature": feat_names,
            "label": pretty_names,
            "mean_abs_shap": mean_abs,
        }
    ).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    importance_df.to_csv(SHAP_IMPORTANCE_PATH, index=False)

    # 1. Global SHAP Importance Bar (top 18)
    top = importance_df.head(18).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    ax.barh(top["label"], top["mean_abs_shap"], color="#1f77b4")
    ax.set_xlabel("Mean |SHAP value| (Impact on Log-Odds of 30-Day Readmission)")
    ax.set_title("Global Top Risk Factors — SHAP Feature Importance")
    fig.tight_layout()
    fig.savefig(figures_dir / "shap_importance_bar.png", dpi=150)
    plt.close(fig)

    # 2. Global SHAP Beeswarm Summary
    X_disp = pd.DataFrame(X_mat, columns=pretty_names)
    plt.figure(figsize=(10.2, 6.8))
    shap.summary_plot(sv, X_disp, max_display=18, show=False)
    plt.title("SHAP Beeswarm — Direction & Magnitude of Top Risk Factors", pad=12)
    plt.tight_layout()
    plt.savefig(figures_dir / "shap_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 3. Dependence plots for top 4 continuous/key drivers
    top4_feats = importance_df["feature"].head(4).tolist()
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2))
    for ax, feat in zip(axes.ravel(), top4_feats):
        f_idx = feat_names.index(feat)
        sc = ax.scatter(
            X_mat[:, f_idx],
            sv[:, f_idx],
            c=probs_sub,
            cmap="coolwarm",
            alpha=0.45,
            s=12,
        )
        ax.axhline(0, color="#666", linestyle="--", linewidth=0.8)
        ax.set_xlabel(prettify_feature_name(feat))
        ax.set_ylabel("SHAP value (log-odds)")
        ax.set_title(f"Dependence: {prettify_feature_name(feat)}")
        plt.colorbar(sc, ax=ax, label="Predicted Risk", shrink=0.85)
    fig.tight_layout()
    fig.savefig(figures_dir / "shap_dependence_top4.png", dpi=150)
    plt.close(fig)

    # 4. Local waterfall examples (High-risk readmitted vs Low-risk not readmitted)
    high_candidates = np.where((y_sub == 1))[0]
    hi_pos = int(high_candidates[np.argmax(probs_sub[high_candidates])]) if len(high_candidates) else int(np.argmax(probs_sub))
    low_candidates = np.where((y_sub == 0))[0]
    lo_pos = int(low_candidates[np.argmin(probs_sub[low_candidates])]) if len(low_candidates) else int(np.argmin(probs_sub))

    for tag, pos, title in [
        ("high_risk", hi_pos, f"Example High-Risk Patient (Pred={probs_sub[hi_pos]*100:.1f}%, Actual={y_sub[hi_pos]})"),
        ("low_risk", lo_pos, f"Example Low-Risk Patient (Pred={probs_sub[lo_pos]*100:.1f}%, Actual={y_sub[lo_pos]})"),
    ]:
        exp = shap.Explanation(
            values=sv[pos],
            base_values=base_val,
            data=X_mat[pos],
            feature_names=pretty_names,
        )
        plt.figure(figsize=(9.5, 5.2))
        shap.plots.waterfall(exp, max_display=12, show=False)
        plt.title(title, pad=12)
        plt.tight_layout()
        plt.savefig(figures_dir / f"shap_waterfall_{tag}.png", dpi=150, bbox_inches="tight")
        plt.close()

    # Append top 10 SHAP drivers to metrics.json for quick reference
    if METRICS_PATH.exists():
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        metrics["top_10_shap_features"] = importance_df.head(10).to_dict(orient="records")
        METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"Saved SHAP importance CSV and 5 figures to {figures_dir}.")
    return importance_df


if __name__ == "__main__":
    run_global_explainability()
