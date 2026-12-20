"""Integrity tests verifying zero patient leakage across splits and saved pipeline."""

import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.data_prep import CLEANED_FILE, GROUP_COL, RAW_TARGET_COL, TARGET_COL
from src.features import FORBIDDEN_FEATURE_COLS
from src.train import METRICS_PATH, PIPELINE_PATH, SPLIT_INDICES_PATH


@pytest.mark.skipif(
    not (CLEANED_FILE.exists() and SPLIT_INDICES_PATH.exists()),
    reason="Cleaned data or split indices not yet generated.",
)
def test_grouped_split_zero_patient_overlap():
    df = pd.read_parquet(CLEANED_FILE, columns=[GROUP_COL, TARGET_COL])
    splits = np.load(SPLIT_INDICES_PATH)
    train_idx = splits["train_idx"]
    test_idx = splits["test_idx"]

    # Complete disjoint partition of cleaned encounters
    assert len(set(train_idx).intersection(set(test_idx))) == 0
    assert len(train_idx) + len(test_idx) == len(df)

    # Zero patient overlap across train and test
    train_patients = set(df.iloc[train_idx][GROUP_COL])
    test_patients = set(df.iloc[test_idx][GROUP_COL])
    assert len(train_patients.intersection(test_patients)) == 0
    assert len(train_patients) + len(test_patients) == df[GROUP_COL].nunique()

    # Positive rate roughly preserved across splits (within 1 percentage point)
    tr_rate = float(df.iloc[train_idx][TARGET_COL].mean())
    te_rate = float(df.iloc[test_idx][TARGET_COL].mean())
    assert abs(tr_rate - te_rate) < 0.01


@pytest.mark.skipif(not PIPELINE_PATH.exists(), reason="Trained pipeline not yet generated.")
def test_pipeline_excludes_forbidden_and_id_features():
    model = joblib.load(PIPELINE_PATH)
    feat_names = set(model.named_steps["pre"].get_feature_names_out())
    for forbidden in FORBIDDEN_FEATURE_COLS:
        assert forbidden not in feat_names
        assert not any(f.startswith(forbidden) for f in feat_names)


@pytest.mark.skipif(not METRICS_PATH.exists(), reason="Metrics JSON not yet generated.")
def test_metrics_report_realistic_non_leaked_scores():
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    assert metrics["split"]["patient_overlap_train_test"] == 0
    assert metrics["split"]["patient_overlap_cv_folds"] == 0
    best = metrics["best_model"]
    test_auc = metrics["test_results"][best]["roc_auc"]
    # Realistic non-leaked range for UCI #296 is ~0.63-0.72
    assert 0.60 <= test_auc <= 0.78, f"Suspicious ROC-AUC {test_auc}; check for data leakage!"
    assert metrics["test_results"][best]["pr_auc"] > metrics["split"]["test_positive_rate"] * 1.5
