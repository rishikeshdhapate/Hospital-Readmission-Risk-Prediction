"""Unit tests for Phase 1 data cleaning rules in src/data_prep.py."""

import numpy as np
import pandas as pd

from src.data_prep import (
    AGE_MIDPOINT_MAP,
    COLUMNS_TO_DROP,
    TERMINAL_DISCHARGE_IDS,
    clean_data,
    parse_ids_mapping,
    IDS_MAPPING_FILE,
)
from src.features import MEDICATION_COLS


def _make_sample_raw_df() -> pd.DataFrame:
    base = {
        "encounter_id": [1, 2, 3, 4, 5],
        "patient_nbr": [100, 100, 200, 300, 400],
        "race": ["Caucasian", "?", "AfricanAmerican", "Hispanic", "Asian"],
        "gender": ["Female", "Male", "Unknown/Invalid", "Female", "Male"],
        "age": ["[70-80)", "[50-60)", "[60-70)", "[80-90)", "[30-40)"],
        "weight": [np.nan, np.nan, "[75-100)", np.nan, np.nan],
        "admission_type_id": [1, 2, 1, 3, 1],
        "discharge_disposition_id": [1, 11, 1, 13, 6],  # 11=Expired, 13=Hospice
        "admission_source_id": [7, 7, 7, 1, 7],
        "time_in_hospital": [4, 6, 3, 5, 2],
        "payer_code": ["MC", np.nan, "BC", "MD", np.nan],
        "medical_specialty": ["InternalMedicine", np.nan, "Cardiology", np.nan, "Family/GeneralPractice"],
        "num_lab_procedures": [40, 50, 30, 45, 20],
        "num_procedures": [1, 2, 0, 1, 0],
        "num_medications": [12, 18, 10, 15, 8],
        "number_outpatient": [0, 1, 0, 0, 0],
        "number_emergency": [1, 0, 0, 2, 0],
        "number_inpatient": [2, 0, 0, 1, 0],
        "diag_1": ["428", "250.8", "486", "401", np.nan],
        "diag_2": ["250", "401", "250", "428", "250"],
        "diag_3": ["401", np.nan, "584", "250", "401"],
        "number_diagnoses": [7, 8, 5, 9, 4],
        "max_glu_serum": ["None", ">200", "None", ">300", "Norm"],
        "A1Cresult": [">8", "None", "Norm", ">7", "None"],
        "change": ["Ch", "No", "No", "Ch", "No"],
        "diabetesMed": ["Yes", "Yes", "No", "Yes", "Yes"],
        "examide": ["No"] * 5,
        "citoglipton": ["No"] * 5,
        "readmitted": ["<30", "NO", ">30", "NO", "<30"],
    }
    for m in MEDICATION_COLS:
        base[m] = ["No"] * 5
    base["insulin"] = ["Up", "Steady", "No", "Down", "Steady"]
    return pd.DataFrame(base)


def test_clean_data_removes_terminal_and_invalid_gender():
    df_raw = _make_sample_raw_df()
    df_clean, report = clean_data(df_raw)

    # Row 2 (disp=11), row 3 (invalid gender), row 4 (disp=13) removed -> 2 rows left
    assert len(df_clean) == 2
    assert not df_clean["discharge_disposition_id"].isin(TERMINAL_DISCHARGE_IDS).any()
    assert not (df_clean["gender"] == "Unknown/Invalid").any()
    assert report["rows_removed_total"] == 3


def test_clean_data_target_age_and_dropped_cols():
    df_raw = _make_sample_raw_df()
    df_clean, _ = clean_data(df_raw)

    assert set(df_clean["readmit_30d"].unique()) == {1}
    assert df_clean["age_midpoint"].tolist() == [AGE_MIDPOINT_MAP["[70-80)"], AGE_MIDPOINT_MAP["[30-40)"]]
    for col in COLUMNS_TO_DROP:
        assert col not in df_clean.columns
    assert "patient_nbr" in df_clean.columns
    assert not df_clean["payer_code"].isna().any()
    assert not df_clean["medical_specialty"].isna().any()


def test_ids_mapping_contains_terminal_codes():
    if IDS_MAPPING_FILE.exists():
        mapping = parse_ids_mapping(IDS_MAPPING_FILE)
        assert "discharge_disposition_id" in mapping
        disp = mapping["discharge_disposition_id"]
        assert "expired" in disp[11].lower()
        assert "hospice" in disp[13].lower()
        assert "hospice" in disp[14].lower()
