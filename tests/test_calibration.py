"""Unit tests for probability calibration and threshold justification utilities."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.calibration import (
    CalibratedReadmissionModel,
    apply_calibrator,
    compute_ece,
    compute_threshold_justification_table,
    fit_calibrator,
)


def test_compute_ece_perfect_vs_miscalibrated():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    p_good = np.array([0.05, 0.05, 0.05, 0.05, 0.95, 0.95, 0.95, 0.95])
    p_bad = np.array([0.8, 0.8, 0.8, 0.8, 0.2, 0.2, 0.2, 0.2])
    assert compute_ece(y, p_good, n_bins=2) < 0.06
    assert compute_ece(y, p_bad, n_bins=2) > 0.6


def test_sigmoid_and_isotonic_calibrators():
    rng = np.random.default_rng(42)
    z = rng.normal(0, 1.5, size=500)
    true_p = 1.0 / (1.0 + np.exp(-z))
    y = rng.binomial(1, true_p)
    # Deliberately over-confident raw probs
    raw_p = 1.0 / (1.0 + np.exp(-2.5 * z))

    for method in ("sigmoid", "isotonic"):
        cal = fit_calibrator(raw_p, y, method=method)
        p_cal = apply_calibrator(cal, raw_p)
        assert p_cal.shape == raw_p.shape
        assert np.all((p_cal >= 0.0) & (p_cal <= 1.0))
        assert compute_ece(y, p_cal) <= compute_ece(y, raw_p) + 0.02

    assert np.allclose(apply_calibrator(None, raw_p), np.clip(raw_p, 1e-6, 1 - 1e-6))


def test_calibrated_wrapper_preserves_named_steps():
    X = pd.DataFrame({"a": [0.0, 1.0, 2.0, 3.0], "b": [1.0, 0.0, 1.0, 0.0]})
    y = np.array([0, 0, 1, 1])
    base = Pipeline([("clf", LogisticRegression())])
    base.fit(X, y)
    raw_p = base.predict_proba(X)[:, 1]
    cal = fit_calibrator(raw_p, y, method="sigmoid")
    wrapper = CalibratedReadmissionModel(base_pipeline=base, calibrator=cal, method="sigmoid")

    assert "clf" in wrapper.named_steps
    probs = wrapper.predict_proba(X)
    assert probs.shape == (4, 2)
    assert np.allclose(probs.sum(axis=1), 1.0)
    preds = wrapper.predict(X, threshold=0.5)
    assert set(preds).issubset({0, 1})


def test_threshold_justification_table_structure():
    rng = np.random.default_rng(7)
    y = rng.binomial(1, 0.12, size=400)
    p = np.clip(y * 0.25 + rng.uniform(0.02, 0.20, size=400), 0.01, 0.99)
    rows = compute_threshold_justification_table(y, p)
    assert len(rows) == 8  # 4 cost ratios + 3 recall targets + top 15%
    for row in rows:
        assert 0.0 < row["threshold"] < 1.0
        assert 0.0 <= row["precision"] <= 1.0
        assert 0.0 <= row["recall"] <= 1.0
        assert row["tp"] + row["fp"] + row["fn"] + row["tn"] == 400
