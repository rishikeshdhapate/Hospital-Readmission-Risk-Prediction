"""Integration tests for src/predict.py against trained pipeline artifacts."""

import pandas as pd
import pytest

from src.predict import PIPELINE_PATH, predict_batch, predict_readmission_risk


@pytest.mark.skipif(not PIPELINE_PATH.exists(), reason="Trained pipeline not yet generated.")
def test_predict_single_patient_risk_ordering():
    high_risk = {
        "age": "[70-80)",
        "gender": "Male",
        "number_inpatient": 5,
        "number_emergency": 3,
        "time_in_hospital": 10,
        "num_medications": 24,
        "discharge_disposition_id": 3,
        "diag_1": "428",
        "A1Cresult": ">8",
        "insulin": "Up",
        "change": "Ch",
    }
    low_risk = {
        "age": "[30-40)",
        "gender": "Female",
        "number_inpatient": 0,
        "number_emergency": 0,
        "time_in_hospital": 2,
        "num_medications": 6,
        "discharge_disposition_id": 1,
        "admission_type_id": 3,
        "diag_1": "577",
        "A1Cresult": "Norm",
        "insulin": "No",
        "change": "No",
    }
    res_high = predict_readmission_risk(high_risk, include_shap=True, top_n_drivers=6)
    res_low = predict_readmission_risk(low_risk, include_shap=True, top_n_drivers=6)

    assert 0.0 <= res_high["probability"] <= 1.0
    assert 0.0 <= res_low["probability"] <= 1.0
    assert res_high["probability"] > res_low["probability"]
    assert res_high["risk_tier"] in {"Low", "Medium", "High"}
    assert len(res_high["top_drivers"]) == 6
    assert len(res_high["recommendations"]) >= 2


@pytest.mark.skipif(not PIPELINE_PATH.exists(), reason="Trained pipeline not yet generated.")
def test_predict_batch_schema():
    df = pd.DataFrame(
        [
            {"age": "[60-70)", "number_inpatient": 2, "time_in_hospital": 5},
            {"age": "[40-50)", "number_inpatient": 0, "time_in_hospital": 2},
        ]
    )
    out = predict_batch(df)
    assert "pred_prob" in out.columns
    assert "risk_tier" in out.columns
    assert len(out) == 2
    assert out["pred_prob"].between(0.0, 1.0).all()
