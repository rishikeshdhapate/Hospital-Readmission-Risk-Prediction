"""Unit tests for domain feature engineering in src/features.py."""

import pandas as pd

from src.features import (
    CATEGORICAL_FEATURES,
    FORBIDDEN_FEATURE_COLS,
    MEDICATION_COLS,
    NUMERIC_FEATURES,
    build_preprocessor,
    engineer_features,
    map_admission_source_group,
    map_discharge_group,
    map_icd9_group,
)


def _sample_clean_df() -> pd.DataFrame:
    row = {
        "patient_nbr": [999, 1000],
        "encounter_id": [11, 12],
        "readmitted": ["<30", "NO"],
        "readmit_30d": [1, 0],
        "race": ["Caucasian", "AfricanAmerican"],
        "gender": ["Female", "Male"],
        "age": ["[70-80)", "[40-50)"],
        "age_midpoint": [75, 45],
        "admission_type_id": [1, 3],
        "discharge_disposition_id": [3, 1],
        "admission_source_id": [7, 1],
        "time_in_hospital": [5, 2],
        "payer_code": ["MC", "BC"],
        "medical_specialty": ["InternalMedicine", "Unknown"],
        "num_lab_procedures": [50, 20],
        "num_procedures": [2, 0],
        "num_medications": [15, 6],
        "number_outpatient": [1, 0],
        "number_emergency": [2, 0],
        "number_inpatient": [3, 0],
        "diag_1": ["428", "250.8"],
        "diag_2": ["250", "V58"],
        "diag_3": ["486", "Unknown"],
        "number_diagnoses": [8, 4],
        "max_glu_serum": [">300", "None"],
        "A1Cresult": [">8", "Norm"],
        "change": ["Ch", "No"],
        "diabetesMed": ["Yes", "Yes"],
    }
    for m in MEDICATION_COLS:
        row[m] = ["No", "No"]
    row["insulin"] = ["Up", "No"]
    row["metformin"] = ["Steady", "Steady"]
    return pd.DataFrame(row)


def test_map_icd9_group_chapters():
    assert map_icd9_group("428") == "Circulatory"
    assert map_icd9_group("250.8") == "Diabetes"
    assert map_icd9_group("486") == "Respiratory"
    assert map_icd9_group("584") == "Genitourinary"
    assert map_icd9_group("V45") == "External/Supplemental"
    assert map_icd9_group("E880") == "External/Supplemental"
    assert map_icd9_group("?") == "Unknown"


def test_map_discharge_and_admission_source_group():
    assert map_discharge_group(1) == "Home"
    assert map_discharge_group(6) == "HomeHealth"
    assert map_discharge_group(3) == "SNF_Rehab_LTC"
    assert map_discharge_group(7) == "LeftAMA"
    assert map_admission_source_group(7) == "EmergencyRoom"
    assert map_admission_source_group(1) == "Referral"
    assert map_admission_source_group(4) == "Transfer"
    assert map_admission_source_group(17) == "Unknown"


def test_lab_not_measured_normalization():
    eng = engineer_features(_sample_clean_df())
    assert eng.loc[1, "max_glu_serum"] == "Not measured"
    assert eng.loc[1, "glu_tested"] == 0
    assert eng.loc[0, "max_glu_serum"] == ">300"
    assert eng.loc[0, "glu_tested"] == 1


def test_target_encoder_mode():
    import numpy as np
    df = pd.concat([_sample_clean_df()] * 6, ignore_index=True)
    y = np.tile([1, 0], 6)
    eng = engineer_features(df)
    pre = build_preprocessor(scale_numeric=True, encoding="target")
    X_out = pre.fit_transform(eng, y)
    assert X_out.shape == (12, len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES))


def test_engineer_features_no_leakage_and_correct_counts():
    eng = engineer_features(_sample_clean_df())
    for forbidden in FORBIDDEN_FEATURE_COLS:
        assert forbidden not in eng.columns

    assert eng.loc[0, "total_prior_visits"] == 6
    assert eng.loc[0, "has_prior_inpatient"] == 1
    assert eng.loc[0, "multiple_prior_inpatient"] == 1
    assert eng.loc[0, "n_diabetes_meds_active"] == 2
    assert eng.loc[0, "n_diabetes_meds_changed"] == 1
    assert eng.loc[0, "insulin_adjusted"] == 1
    assert eng.loc[0, "a1c_very_high"] == 1
    assert eng.loc[0, "glu_very_high"] == 1
    assert eng.loc[1, "total_prior_visits"] == 0
    assert eng.loc[1, "a1c_tested"] == 1
    assert eng.loc[1, "a1c_high"] == 0

    for col in NUMERIC_FEATURES + CATEGORICAL_FEATURES:
        assert col in eng.columns, f"Missing expected feature column: {col}"


def test_preprocessor_handles_unseen_categories():
    eng = engineer_features(_sample_clean_df())
    pre = build_preprocessor(scale_numeric=True, min_frequency=1)
    X_fit = pre.fit_transform(eng)
    assert X_fit.shape[0] == 2

    eng_unseen = eng.copy()
    eng_unseen.loc[0, "medical_specialty"] = "BrandNewUnseenSpecialty"
    X_tr = pre.transform(eng_unseen)
    assert X_tr.shape == X_fit.shape
