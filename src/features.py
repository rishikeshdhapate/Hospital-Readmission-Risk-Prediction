"""Domain-specific feature engineering and leakage-free sklearn preprocessing.

All transformers are pure/stateless or fitted strictly inside sklearn Pipeline
on training folds only. Never uses patient_nbr, encounter_id, or readmitted.
"""

from __future__ import annotations

import re
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

from src.data_prep import AGE_MIDPOINT_MAP, GROUP_COL, RAW_TARGET_COL, TARGET_COL

# 21 active diabetes medication columns present after dropping examide & citoglipton
MEDICATION_COLS: tuple[str, ...] = (
    "metformin",
    "repaglinide",
    "nateglinide",
    "chlorpropamide",
    "glimepiride",
    "acetohexamide",
    "glipizide",
    "glyburide",
    "tolbutamide",
    "pioglitazone",
    "rosiglitazone",
    "acarbose",
    "miglitol",
    "troglitazone",
    "tolazamide",
    "insulin",
    "glyburide-metformin",
    "glipizide-metformin",
    "glimepiride-pioglitazone",
    "metformin-rosiglitazone",
    "metformin-pioglitazone",
)

ORAL_MED_COLS: tuple[str, ...] = tuple(c for c in MEDICATION_COLS if c != "insulin")

# Columns never allowed inside model features
FORBIDDEN_FEATURE_COLS: frozenset[str] = frozenset(
    {
        "encounter_id",
        GROUP_COL,
        RAW_TARGET_COL,
        TARGET_COL,
        "admission_type_desc",
        "discharge_disposition_desc",
        "admission_source_desc",
    }
)


def map_icd9_group(code: object) -> str:
    """Group ICD-9 diagnosis code into standard 9 clinical chapters (Strack et al. 2014)."""
    if code is None or (isinstance(code, float) and np.isnan(code)):
        return "Unknown"
    s = str(code).strip()
    if not s or s.lower() in {"?", "unknown", "nan"}:
        return "Unknown"
    if s.startswith(("V", "E", "v", "e")):
        return "External/Supplemental"

    match = re.match(r"^(\d+)", s)
    if not match:
        return "Other"
    num = float(s) if re.match(r"^\d+(\.\d+)?$", s) else float(match.group(1))

    if 390 <= num <= 459 or num == 785:
        return "Circulatory"
    if 460 <= num <= 519 or num == 786:
        return "Respiratory"
    if 520 <= num <= 579 or num == 787:
        return "Digestive"
    if 250 <= num < 251:
        return "Diabetes"
    if 800 <= num <= 999:
        return "Injury"
    if 710 <= num <= 739:
        return "Musculoskeletal"
    if 580 <= num <= 629 or num == 788:
        return "Genitourinary"
    if 140 <= num <= 239:
        return "Neoplasms"
    return "Other"


def map_discharge_group(disp_id: object) -> str:
    """Group discharge_disposition_id into clinically actionable destination buckets."""
    try:
        did = int(disp_id)
    except (TypeError, ValueError):
        return "Other"
    if did == 1:
        return "Home"
    if did in (6, 8):
        return "HomeHealth"
    if did in (3, 4, 5, 22, 23, 24, 30):
        return "SNF_Rehab_LTC"
    if did in (2, 28, 29):
        return "ShortTermHospital_Transfer"
    if did == 7:
        return "LeftAMA"
    if did in (18, 25, 26):
        return "Unknown"
    return "Other"


def map_admission_type_group(adm_id: object) -> str:
    try:
        aid = int(adm_id)
    except (TypeError, ValueError):
        return "Unknown"
    if aid == 1:
        return "Emergency"
    if aid == 2:
        return "Urgent"
    if aid == 3:
        return "Elective"
    if aid == 7:
        return "TraumaCenter"
    if aid in (5, 6, 8):
        return "Unknown"
    return "Other"


def map_admission_source_group(src_id: object) -> str:
    """Group admission_source_id into clinically actionable entry-point buckets."""
    try:
        sid = int(src_id)
    except (TypeError, ValueError):
        return "Unknown"
    if sid == 7:
        return "EmergencyRoom"
    if sid in (1, 2, 3):
        return "Referral"
    if sid in (4, 5, 6, 10, 18, 22, 25):
        return "Transfer"
    if sid in (9, 15, 17, 20, 21):
        return "Unknown"
    return "Other"


def _normalize_lab_category(series: pd.Series) -> pd.Series:
    """Normalize missing/'?'/'None' lab results to explicit 'Not measured' category."""
    s = series.fillna("Not measured").astype(str).str.strip()
    return s.where(~s.str.lower().isin({"", "?", "none", "nan", "not measured"}), "Not measured")


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-engineered features from a cleaned encounter dataframe.

    Safe to call on a single-row dataframe (for live Streamlit prediction) as well
    as full datasets. Does not fit any parameters on the data.
    """
    out = df.copy()

    # Ensure age_midpoint exists if raw age bin is passed
    if "age_midpoint" not in out.columns and "age" in out.columns:
        out["age_midpoint"] = out["age"].map(AGE_MIDPOINT_MAP).fillna(65).astype(int)

    # 1. ICD-9 diagnosis chapters
    for idx in (1, 2, 3):
        col = f"diag_{idx}"
        if col in out.columns:
            out[f"{col}_group"] = out[col].apply(map_icd9_group)
        else:
            out[f"{col}_group"] = "Unknown"

    # Secondary diabetes indicator (comorbid or primary diabetes dx)
    out["has_primary_diabetes_dx"] = (out["diag_1_group"] == "Diabetes").astype(int)
    out["has_circulatory_dx"] = (
        (out["diag_1_group"] == "Circulatory")
        | (out["diag_2_group"] == "Circulatory")
        | (out["diag_3_group"] == "Circulatory")
    ).astype(int)
    out["n_distinct_dx_groups"] = out[["diag_1_group", "diag_2_group", "diag_3_group"]].nunique(axis=1)

    # 2. Grouped admission & discharge categories
    out["discharge_group"] = out["discharge_disposition_id"].apply(map_discharge_group)
    out["admission_type_group"] = out["admission_type_id"].apply(map_admission_type_group)
    out["admission_source_group"] = out["admission_source_id"].apply(map_admission_source_group)

    # Keep IDs as categorical strings as well so pipeline can learn specific dispositions
    for id_col in ("admission_type_id", "discharge_disposition_id", "admission_source_id"):
        if id_col in out.columns:
            out[f"{id_col}_cat"] = out[id_col].astype(str)

    # 3. Prior healthcare utilization features
    out_visits = pd.to_numeric(out["number_outpatient"], errors="coerce").fillna(0)
    ed_visits = pd.to_numeric(out["number_emergency"], errors="coerce").fillna(0)
    inp_visits = pd.to_numeric(out["number_inpatient"], errors="coerce").fillna(0)

    out["total_prior_visits"] = out_visits + ed_visits + inp_visits
    out["log_total_prior_visits"] = np.log1p(out["total_prior_visits"].clip(lower=0))
    out["log_number_inpatient"] = np.log1p(inp_visits.clip(lower=0))
    out["has_prior_inpatient"] = (inp_visits > 0).astype(int)
    out["has_prior_emergency"] = (ed_visits > 0).astype(int)
    out["multiple_prior_inpatient"] = (inp_visits >= 2).astype(int)
    denom = out["total_prior_visits"].replace(0, np.nan)
    out["inpatient_visit_ratio"] = (inp_visits / denom).fillna(0.0)
    out["emergency_visit_ratio"] = (ed_visits / denom).fillna(0.0)

    # LACE-inspired utilization + LOS proxy score (non-leaking, encounter-level)
    los = pd.to_numeric(out["time_in_hospital"], errors="coerce").fillna(1).clip(lower=1)
    n_meds = pd.to_numeric(out["num_medications"], errors="coerce").fillna(0)
    n_labs = pd.to_numeric(out["num_lab_procedures"], errors="coerce").fillna(0)
    n_procs = pd.to_numeric(out["num_procedures"], errors="coerce").fillna(0)
    n_diag = pd.to_numeric(out["number_diagnoses"], errors="coerce").fillna(0)

    out["meds_per_day"] = n_meds / los
    out["labs_per_day"] = n_labs / los
    out["procs_per_day"] = n_procs / los
    out["diag_per_day"] = n_diag / los
    out["total_clinical_intensity"] = n_labs + (n_procs * 5.0) + n_meds

    # 4. Diabetes medication complexity & titration features
    med_present = [c for c in MEDICATION_COLS if c in out.columns]
    if med_present:
        med_df = out[med_present].fillna("No")
        out["n_diabetes_meds_active"] = (med_df != "No").sum(axis=1)
        out["n_diabetes_meds_changed"] = med_df.isin(["Up", "Down"]).sum(axis=1)
        out["n_diabetes_meds_up"] = (med_df == "Up").sum(axis=1)
        out["n_diabetes_meds_down"] = (med_df == "Down").sum(axis=1)
    else:
        out["n_diabetes_meds_active"] = 0
        out["n_diabetes_meds_changed"] = 0
        out["n_diabetes_meds_up"] = 0
        out["n_diabetes_meds_down"] = 0

    if "insulin" in out.columns:
        ins = out["insulin"].fillna("No")
        out["insulin_active"] = (ins != "No").astype(int)
        out["insulin_adjusted"] = ins.isin(["Up", "Down"]).astype(int)
    else:
        out["insulin_active"] = 0
        out["insulin_adjusted"] = 0

    oral_present = [c for c in ORAL_MED_COLS if c in out.columns]
    if oral_present:
        out["n_oral_diabetes_meds"] = (out[oral_present].fillna("No") != "No").sum(axis=1)
    else:
        out["n_oral_diabetes_meds"] = 0

    # Binary indicators for change & diabetesMed columns
    out["med_change_flag"] = (out["change"].fillna("No") == "Ch").astype(int) if "change" in out.columns else 0
    out["diabetes_med_flag"] = (
        (out["diabetesMed"].fillna("No") == "Yes").astype(int) if "diabetesMed" in out.columns else 0
    )

    # 5. Lab testing & glycemic control flags (explicit "Not measured" category)
    if "A1Cresult" in out.columns:
        a1c = _normalize_lab_category(out["A1Cresult"])
        out["A1Cresult"] = a1c
        out["a1c_tested"] = (a1c != "Not measured").astype(int)
        out["a1c_high"] = a1c.isin([">7", ">8"]).astype(int)
        out["a1c_very_high"] = (a1c == ">8").astype(int)
    else:
        out["a1c_tested"] = 0
        out["a1c_high"] = 0
        out["a1c_very_high"] = 0

    if "max_glu_serum" in out.columns:
        glu = _normalize_lab_category(out["max_glu_serum"])
        out["max_glu_serum"] = glu
        out["glu_tested"] = (glu != "Not measured").astype(int)
        out["glu_high"] = glu.isin([">200", ">300"]).astype(int)
        out["glu_very_high"] = (glu == ">300").astype(int)
    else:
        out["glu_tested"] = 0
        out["glu_high"] = 0
        out["glu_very_high"] = 0

    # Drop forbidden columns if present (callers keep patient_nbr/target separately)
    drop_raw_high_card = [c for c in ("diag_1", "diag_2", "diag_3") if c in out.columns]
    cols_to_remove = [c for c in list(FORBIDDEN_FEATURE_COLS) + drop_raw_high_card if c in out.columns]
    out = out.drop(columns=cols_to_remove)
    return out


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Sklearn-compatible wrapper around engineer_features()."""

    def fit(self, X: pd.DataFrame, y: Iterable[int] | None = None) -> "FeatureEngineer":
        self.input_columns_ = list(X.columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=getattr(self, "input_columns_", None))
        return engineer_features(X)


NUMERIC_FEATURES: list[str] = [
    "age_midpoint",
    "time_in_hospital",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "number_diagnoses",
    "has_primary_diabetes_dx",
    "has_circulatory_dx",
    "n_distinct_dx_groups",
    "total_prior_visits",
    "log_total_prior_visits",
    "log_number_inpatient",
    "has_prior_inpatient",
    "has_prior_emergency",
    "multiple_prior_inpatient",
    "inpatient_visit_ratio",
    "emergency_visit_ratio",
    "meds_per_day",
    "labs_per_day",
    "procs_per_day",
    "diag_per_day",
    "total_clinical_intensity",
    "n_diabetes_meds_active",
    "n_diabetes_meds_changed",
    "n_diabetes_meds_up",
    "n_diabetes_meds_down",
    "insulin_active",
    "insulin_adjusted",
    "n_oral_diabetes_meds",
    "med_change_flag",
    "diabetes_med_flag",
    "a1c_tested",
    "a1c_high",
    "a1c_very_high",
    "glu_tested",
    "glu_high",
    "glu_very_high",
]

CATEGORICAL_FEATURES: list[str] = [
    "race",
    "gender",
    "age",
    "payer_code",
    "medical_specialty",
    "max_glu_serum",
    "A1Cresult",
    "change",
    "diabetesMed",
    "insulin",
    "metformin",
    "glipizide",
    "glyburide",
    "glimepiride",
    "pioglitazone",
    "rosiglitazone",
    "repaglinide",
    "diag_1_group",
    "diag_2_group",
    "diag_3_group",
    "discharge_group",
    "admission_type_group",
    "admission_source_group",
    "admission_type_id_cat",
    "discharge_disposition_id_cat",
    "admission_source_id_cat",
]


def get_feature_columns() -> tuple[list[str], list[str]]:
    return list(NUMERIC_FEATURES), list(CATEGORICAL_FEATURES)


def build_preprocessor(
    scale_numeric: bool = True,
    min_frequency: int = 100,
    encoding: str = "onehot",
) -> ColumnTransformer:
    """Create ColumnTransformer fitted inside CV folds (prevents leakage).

    Args:
        scale_numeric: Whether to apply StandardScaler to numeric features.
        min_frequency: Minimum count threshold for OneHotEncoder infrequent grouping.
        encoding: 'onehot' (default) or 'target' (internal cross-fitted TargetEncoder).
    """
    num_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    if encoding == "onehot":
        encoder: object = OneHotEncoder(
            handle_unknown="infrequent_if_exist",
            min_frequency=min_frequency,
            sparse_output=False,
        )
    elif encoding == "target":
        encoder = TargetEncoder(
            target_type="binary",
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
            smooth="auto",
        )
    else:
        raise ValueError(f"Unsupported encoding '{encoding}'. Choose 'onehot' or 'target'.")

    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("encoder", encoder),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), list(NUMERIC_FEATURES)),
            ("cat", cat_pipeline, list(CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
