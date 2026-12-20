"""Probability calibration wrapper, ECE metric, and cost-ratio threshold utilities."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, confusion_matrix, f1_score, precision_score, recall_score


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) using equal-frequency (quantile) bins."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(y_prob, quantiles))
    if len(edges) < 2:
        return float(abs(y_true.mean() - y_prob.mean()))
    bin_ids = np.digitize(y_prob, edges[1:-1], right=True)
    ece = 0.0
    n = len(y_true)
    for b in range(len(edges) - 1):
        mask = bin_ids == b
        if np.any(mask):
            ece += (mask.sum() / n) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
    return float(ece)


def fit_calibrator(
    oof_prob: np.ndarray,
    y_true: np.ndarray,
    method: str = "sigmoid",
) -> Any:
    """Fit Platt (sigmoid) or Isotonic probability calibrator on out-of-fold probabilities."""
    p = np.clip(np.asarray(oof_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    y = np.asarray(y_true, dtype=int)
    if method == "none":
        return None
    if method == "sigmoid":
        logits = np.log(p / (1.0 - p)).reshape(-1, 1)
        lr = LogisticRegression(C=1e4, max_iter=1000)
        lr.fit(logits, y)
        return ("sigmoid", lr)
    if method == "isotonic":
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(p, y)
        return ("isotonic", iso)
    raise ValueError(f"Unknown calibration method: {method}")


def apply_calibrator(calibrator: Any, prob: np.ndarray) -> np.ndarray:
    """Apply fitted calibrator tuple ('sigmoid'|'isotonic', model) to probabilities."""
    p = np.clip(np.asarray(prob, dtype=float), 1e-6, 1.0 - 1e-6)
    if calibrator is None:
        return p
    method, model = calibrator
    if method == "sigmoid":
        logits = np.log(p / (1.0 - p)).reshape(-1, 1)
        return np.clip(model.predict_proba(logits)[:, 1], 0.0, 1.0)
    if method == "isotonic":
        return np.clip(model.predict(p), 0.0, 1.0)
    raise ValueError(f"Unknown calibrator method: {method}")


class CalibratedReadmissionModel(BaseEstimator, ClassifierMixin):
    """Wraps a fitted sklearn Pipeline (fe -> pre -> clf) with an optional OOF calibrator.

    Preserves `.named_steps` so SHAP TreeExplainer can access the raw tree estimator directly
    while `.predict_proba()` returns calibrated probabilities.
    """

    def __init__(self, base_pipeline: Any, calibrator: Any = None, method: str = "none"):
        self.base_pipeline = base_pipeline
        self.calibrator = calibrator
        self.method = method
        self.classes_ = np.array([0, 1])

    @property
    def named_steps(self) -> dict[str, Any]:
        return self.base_pipeline.named_steps

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "CalibratedReadmissionModel":
        self.base_pipeline.fit(X, y)
        return self

    def predict_proba_uncalibrated(self, X: pd.DataFrame) -> np.ndarray:
        return self.base_pipeline.predict_proba(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        raw_p1 = self.base_pipeline.predict_proba(X)[:, 1]
        cal_p1 = apply_calibrator(self.calibrator, raw_p1)
        return np.column_stack([1.0 - cal_p1, cal_p1])

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)


def compute_threshold_justification_table(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    cost_ratios: tuple[float, ...] = (5.0, 10.0, 15.0, 20.0),
    recall_targets: tuple[float, ...] = (0.50, 0.60, 0.70),
) -> list[dict[str, Any]]:
    """Build threshold justification table spanning cost ratios and recall targets."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    rows: list[dict[str, Any]] = []

    def _summarize(strategy: str, t: float, notes: str) -> dict[str, Any]:
        t = float(np.clip(t, 0.01, 0.99))
        yhat = (y_prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, yhat, labels=[0, 1]).ravel()
        return {
            "strategy": strategy,
            "threshold": round(t, 4),
            "flagged_pct": round(float(yhat.mean() * 100.0), 1),
            "precision": round(float(precision_score(y_true, yhat, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, yhat, zero_division=0)), 4),
            "f1": round(float(f1_score(y_true, yhat, zero_division=0)), 4),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "tn": int(tn),
            "notes": notes,
        }

    # Cost-ratio Bayes-optimal thresholds: t* = C_fp / (C_fn + C_fp) = 1 / (ratio + 1)
    for ratio in cost_ratios:
        t_star = 1.0 / (ratio + 1.0)
        rows.append(
            _summarize(
                f"Cost ratio {int(ratio)}:1 (FN:FP)",
                t_star,
                f"Bayes-optimal assuming missed readmission costs {int(ratio)}x an outreach call",
            )
        )

    # Recall-target thresholds (highest threshold achieving >= target recall)
    grid = np.linspace(0.01, 0.90, 450)
    for target_rec in recall_targets:
        chosen = 0.01
        for g in grid:
            rec = recall_score(y_true, (y_prob >= g).astype(int), zero_division=0)
            if rec >= target_rec:
                chosen = float(g)
            else:
                break
        rows.append(
            _summarize(
                f"Recall >= {int(target_rec * 100)}%",
                chosen,
                f"Highest threshold guaranteeing at least {int(target_rec * 100)}% sensitivity",
            )
        )

    # Operational Top 15% capacity threshold
    t_top15 = float(np.quantile(y_prob, 0.85))
    rows.append(
        _summarize(
            "Top 15% Capacity (High-Risk Tier)",
            t_top15,
            "Matches fixed transitional-care staffing capacity (15% of discharges)",
        )
    )
    return rows
