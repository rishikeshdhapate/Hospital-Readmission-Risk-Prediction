"""Reusable inference helper for single-encounter and batch readmission risk scoring."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.data_prep import AGE_MIDPOINT_MAP
from src.explain import explain_single_row
from src.features import MEDICATION_COLS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
PIPELINE_PATH = MODELS_DIR / "readmission_pipeline.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"


def _default_encounter_template() -> dict[str, Any]:
    """Complete raw schema expected by FeatureEngineer inside the saved pipeline."""
    row: dict[str, Any] = {
        "race": "Caucasian",
        "gender": "Female",
        "age": "[70-80)",
        "age_midpoint": 75,
        "admission_type_id": 1,
        "discharge_disposition_id": 1,
        "admission_source_id": 7,
        "time_in_hospital": 4,
        "payer_code": "MC",
        "medical_specialty": "InternalMedicine",
        "num_lab_procedures": 44,
        "num_procedures": 1,
        "num_medications": 15,
        "number_outpatient": 0,
        "number_emergency": 0,
        "number_inpatient": 0,
        "diag_1": "428",
        "diag_2": "250",
        "diag_3": "401",
        "number_diagnoses": 8,
        "max_glu_serum": "None",
        "A1Cresult": "None",
        "change": "No",
        "diabetesMed": "Yes",
    }
    for med in MEDICATION_COLS:
        row[med] = "No"
    row["insulin"] = "Steady"
    return row


def load_artifacts(
    pipeline_path: Path = PIPELINE_PATH,
    metrics_path: Path = METRICS_PATH,
) -> tuple[Any, dict[str, Any]]:
    pipe = joblib.load(pipeline_path)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    return pipe, metrics


def classify_risk_tier(prob: float, thresholds: dict[str, float]) -> str:
    high_t = thresholds.get("high_risk", 0.17)
    med_t = thresholds.get("medium_risk", 0.10)
    if prob >= high_t:
        return "High"
    if prob >= med_t:
        return "Medium"
    return "Low"


def build_care_recommendations(encounter: dict[str, Any], tier: str) -> list[str]:
    """Generate actionable, rule-based clinician transition-of-care recommendations."""
    recs: list[str] = []
    disp_id = int(encounter.get("discharge_disposition_id", 1))
    prior_inp = int(encounter.get("number_inpatient", 0))
    prior_ed = int(encounter.get("number_emergency", 0))
    med_changed = str(encounter.get("change", "No")) == "Ch" or str(encounter.get("insulin", "No")) in ("Up", "Down")
    a1c = str(encounter.get("A1Cresult", "Not measured"))

    if tier == "High":
        if disp_id == 1 and prior_inp >= 1:
            recs.append(
                "Priority outreach: Follow-up call within 48 hours (High risk + discharged to home + prior inpatient visits) "
                "plus 7-day PCP/endocrinology visit."
            )
        else:
            recs.append(
                "Enroll in intensive 30-day Transitional Care Management (TCM): 48-hr RN call + 7-day outpatient follow-up."
            )
        if med_changed:
            recs.append(
                "Pharmacist medication review (High risk + medication changes): teach-back reconciliation & verify pharmacy fill before discharge."
            )
    elif tier == "Medium":
        recs.append("Send discharge instructions and schedule a 7-day check-in call plus 14-day outpatient follow-up.")
        if med_changed:
            recs.append("Confirm medication understanding and dosage updates during the 7-day check-in.")
    else:
        recs.append("Standard discharge education, red-flag return precautions, and routine 30-day PCP follow-up.")

    if prior_inp >= 1 and not (tier == "High" and disp_id == 1):
        recs.append("Prior inpatient admission detected: assign care navigator and review prior discharge failure modes.")
    if prior_ed >= 1:
        recs.append("Recent ED utilization: confirm 24/7 clinic triage access number and early-symptom action plan.")
    if a1c in (">7", ">8"):
        recs.append("Elevated HbA1c (>7%): initiate diabetes self-management education (DSMES) & glucose log review.")
    elif a1c in ("None", "Not measured"):
        recs.append("No inpatient HbA1c recorded: order outpatient HbA1c check if not completed in the past 90 days.")
    if disp_id in (3, 4, 5, 22, 23, 24, 30):
        recs.append("Transfer to SNF/Rehab/LTC: perform warm nurse-to-nurse handoff with updated insulin scale & med list.")
    if disp_id == 7:
        recs.append("Left Against Medical Advice (AMA): urgent outreach within 24 hours, address barriers, ensure rescue meds.")
    if int(encounter.get("num_medications", 0)) >= 18:
        recs.append("High polypharmacy burden (18+ meds): conduct deprescribing & adherence/cost barrier screening.")
    return recs


def prepare_encounter_df(records: list[dict[str, Any]] | pd.DataFrame) -> pd.DataFrame:
    """Fill missing optional raw fields from defaults so partial inputs score cleanly."""
    template = _default_encounter_template()
    if isinstance(records, pd.DataFrame):
        raw_df = records.copy()
        for col, default_val in template.items():
            if col not in raw_df.columns:
                raw_df[col] = default_val
            else:
                raw_df[col] = raw_df[col].fillna(default_val)
    else:
        rows = []
        for rec in records:
            merged = dict(template)
            merged.update({k: v for k, v in rec.items() if v is not None})
            rows.append(merged)
        raw_df = pd.DataFrame(rows)

    raw_df["age_midpoint"] = raw_df["age"].map(AGE_MIDPOINT_MAP).fillna(raw_df["age_midpoint"]).astype(int)
    return raw_df


def predict_readmission_risk(
    encounter: dict[str, Any],
    pipe: Any | None = None,
    metrics: dict[str, Any] | None = None,
    include_shap: bool = True,
    top_n_drivers: int = 8,
) -> dict[str, Any]:
    """Predict 30-day readmission probability, risk tier, SHAP drivers, and checklist."""
    if pipe is None or metrics is None:
        pipe, metrics = load_artifacts()

    df_in = prepare_encounter_df([encounter])
    prob = float(np.clip(pipe.predict_proba(df_in)[:, 1][0], 0.0, 1.0))
    thresholds = metrics.get("best_model_thresholds", {"high_risk": 0.17, "medium_risk": 0.10})
    tier = classify_risk_tier(prob, thresholds)

    result: dict[str, Any] = {
        "probability": prob,
        "risk_pct": round(prob * 100.0, 1),
        "risk_tier": tier,
        "thresholds": thresholds,
        "recommendations": build_care_recommendations(df_in.iloc[0].to_dict(), tier),
    }

    if include_shap:
        base_val, contrib_df = explain_single_row(pipe, df_in, top_n=top_n_drivers)
        result["shap_base_value"] = base_val
        result["top_drivers"] = contrib_df.to_dict(orient="records")

    return result


def predict_batch(
    df: pd.DataFrame,
    pipe: Any | None = None,
    metrics: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Batch-score a dataframe of encounters and append pred_prob and risk_tier."""
    if pipe is None or metrics is None:
        pipe, metrics = load_artifacts()
    df_in = prepare_encounter_df(df)
    probs = np.clip(pipe.predict_proba(df_in)[:, 1], 0.0, 1.0)
    thresholds = metrics.get("best_model_thresholds", {"high_risk": 0.17, "medium_risk": 0.10})
    out = df.copy()
    out["pred_prob"] = probs
    out["risk_tier"] = [classify_risk_tier(float(p), thresholds) for p in probs]
    return out
