"""Phase 3: Leakage-free modeling, PR-AUC tuning, probability calibration & evaluation.

- Zero patient leakage: GroupShuffleSplit (80/20) on patient_nbr for untouched test set,
  and StratifiedGroupKFold(5) on patient_nbr inside train for CV, tuning, and OOF calibration.
- Compares baselines (Dummy, Logistic Regression, Logistic + in-fold SMOTE, Random Forest,
  LightGBM, LightGBM weighted, XGBoost, XGBoost weighted).
- Tunes best model family with RandomizedSearchCV optimizing PR-AUC (average_precision).
- Evaluates Platt (sigmoid) vs. Isotonic calibration strictly on out-of-fold predictions.
- Exports calibrated wrapper pipeline (preserving .named_steps for SHAP) + rich metrics.json.
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from scipy.stats import randint, uniform
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, RandomizedSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.calibration import (
    CalibratedReadmissionModel,
    apply_calibrator,
    compute_ece,
    compute_threshold_justification_table,
    fit_calibrator,
)
from src.data_prep import CLEANED_FILE, GROUP_COL, PROCESSED_DIR, RAW_TARGET_COL, TARGET_COL
from src.evaluate import (
    compute_classification_metrics,
    compute_subgroup_fairness,
    find_optimal_thresholds,
    generate_evaluation_figures,
    generate_fairness_distribution_figure,
    simulate_cost_impact,
)
from src.explain import prettify_feature_name
from src.features import (
    FeatureEngineer,
    build_preprocessor,
    map_admission_type_group,
    map_discharge_group,
    map_icd9_group,
)

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
PIPELINE_PATH = MODELS_DIR / "readmission_pipeline.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"
TEST_SCORED_PATH = PROCESSED_DIR / "test_scored.parquet"
FAIRNESS_PATH = PROCESSED_DIR / "subgroup_fairness.csv"
SPLIT_INDICES_PATH = PROCESSED_DIR / "split_indices.npz"


def build_candidate_models(pos_weight: float) -> dict[str, Any]:
    """Return mapping: name -> sklearn/imblearn Pipeline (pre -> clf)."""
    return {
        "dummy_prior": Pipeline(
            [
                ("pre", build_preprocessor(scale_numeric=False, min_frequency=200)),
                ("clf", DummyClassifier(strategy="prior")),
            ]
        ),
        "logistic_regression": Pipeline(
            [
                ("pre", build_preprocessor(scale_numeric=True, min_frequency=200)),
                (
                    "clf",
                    LogisticRegression(
                        C=0.15,
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
        "logistic_smote": ImbPipeline(
            [
                ("pre", build_preprocessor(scale_numeric=True, min_frequency=200)),
                ("smote", SMOTE(sampling_strategy=0.35, k_neighbors=5, random_state=42)),
                (
                    "clf",
                    LogisticRegression(
                        C=0.15,
                        max_iter=1000,
                        random_state=42,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("pre", build_preprocessor(scale_numeric=False, min_frequency=200)),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=160,
                        max_depth=12,
                        min_samples_leaf=25,
                        max_samples=0.75,
                        max_features="sqrt",
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=42,
                    ),
                ),
            ]
        ),
        "lightgbm": Pipeline(
            [
                ("pre", build_preprocessor(scale_numeric=False, min_frequency=200)),
                (
                    "clf",
                    LGBMClassifier(
                        n_estimators=350,
                        learning_rate=0.04,
                        num_leaves=31,
                        min_child_samples=60,
                        subsample=0.8,
                        subsample_freq=1,
                        colsample_bytree=0.75,
                        reg_alpha=1.5,
                        reg_lambda=3.0,
                        random_state=42,
                        n_jobs=4,
                        verbose=-1,
                    ),
                ),
            ]
        ),
        "lightgbm_weighted": Pipeline(
            [
                ("pre", build_preprocessor(scale_numeric=False, min_frequency=200)),
                (
                    "clf",
                    LGBMClassifier(
                        n_estimators=320,
                        learning_rate=0.04,
                        num_leaves=31,
                        min_child_samples=60,
                        subsample=0.8,
                        subsample_freq=1,
                        colsample_bytree=0.75,
                        reg_alpha=1.5,
                        reg_lambda=3.0,
                        scale_pos_weight=pos_weight,
                        random_state=42,
                        n_jobs=4,
                        verbose=-1,
                    ),
                ),
            ]
        ),
        "xgboost": Pipeline(
            [
                ("pre", build_preprocessor(scale_numeric=False, min_frequency=200)),
                (
                    "clf",
                    XGBClassifier(
                        n_estimators=350,
                        learning_rate=0.04,
                        max_depth=4,
                        min_child_weight=25,
                        subsample=0.8,
                        colsample_bytree=0.75,
                        reg_alpha=1.5,
                        reg_lambda=3.0,
                        eval_metric="logloss",
                        tree_method="hist",
                        random_state=42,
                        n_jobs=4,
                    ),
                ),
            ]
        ),
        "xgboost_weighted": Pipeline(
            [
                ("pre", build_preprocessor(scale_numeric=False, min_frequency=200)),
                (
                    "clf",
                    XGBClassifier(
                        n_estimators=350,
                        learning_rate=0.04,
                        max_depth=4,
                        min_child_weight=25,
                        subsample=0.8,
                        colsample_bytree=0.75,
                        reg_alpha=1.5,
                        reg_lambda=3.0,
                        scale_pos_weight=pos_weight,
                        eval_metric="logloss",
                        tree_method="hist",
                        random_state=42,
                        n_jobs=4,
                    ),
                ),
            ]
        ),
    }


def _assert_zero_group_overlap(groups: np.ndarray, folds: list[tuple[np.ndarray, np.ndarray]]) -> None:
    for i, (tr, va) in enumerate(folds):
        overlap = set(groups[tr]).intersection(set(groups[va]))
        assert len(overlap) == 0, f"Leakage in CV fold {i}: {len(overlap)} overlapping patients!"


def _tune_lightgbm_pr_auc(
    X_train_eng: pd.DataFrame,
    y_train: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    n_iter: int = 18,
    random_state: int = 42,
) -> tuple[Pipeline, dict[str, Any]]:
    """Run RandomizedSearchCV over LightGBM optimizing PR-AUC (average_precision)."""
    print(f"\nRunning RandomizedSearchCV ({n_iter} candidates x {len(folds)} grouped folds, scoring=average_precision)...", flush=True)
    t0 = time.time()

    search_pipe = Pipeline(
        [
            ("pre", build_preprocessor(scale_numeric=False, min_frequency=200)),
            (
                "clf",
                LGBMClassifier(
                    subsample_freq=1,
                    random_state=random_state,
                    n_jobs=4,
                    verbose=-1,
                ),
            ),
        ]
    )
    param_dist = {
        "clf__n_estimators": randint(220, 620),
        "clf__learning_rate": uniform(0.015, 0.045),
        "clf__num_leaves": randint(15, 50),
        "clf__max_depth": [-1, 4, 5, 6, 8],
        "clf__min_child_samples": randint(40, 140),
        "clf__subsample": uniform(0.65, 0.30),
        "clf__colsample_bytree": uniform(0.55, 0.35),
        "clf__reg_alpha": uniform(0.5, 4.5),
        "clf__reg_lambda": uniform(1.0, 8.0),
    }

    search = RandomizedSearchCV(
        estimator=search_pipe,
        param_distributions=param_dist,
        n_iter=n_iter,
        scoring="average_precision",
        cv=folds,
        refit=True,
        random_state=random_state,
        n_jobs=1,
        verbose=0,
    )
    search.fit(X_train_eng, y_train)
    elapsed = round(float(time.time() - t0), 1)

    best_params_clean = {
        k.replace("clf__", ""): (round(float(v), 4) if isinstance(v, (float, np.floating)) else int(v) if isinstance(v, (int, np.integer)) else v)
        for k, v in search.best_params_.items()
    }
    tuning_info = {
        "method": "RandomizedSearchCV (StratifiedGroupKFold on patient_nbr)",
        "scoring": "average_precision (PR-AUC)",
        "n_iter": int(n_iter),
        "best_cv_pr_auc": round(float(search.best_score_), 4),
        "best_params": best_params_clean,
        "elapsed_sec": elapsed,
    }
    print(f"  Tuned LightGBM best CV PR-AUC={tuning_info['best_cv_pr_auc']:.4f} ({elapsed}s) | params={best_params_clean}", flush=True)
    return search.best_estimator_, tuning_info


def run_training(
    cleaned_path: Path = CLEANED_FILE,
    n_splits: int = 5,
    test_size: float = 0.20,
    tune_n_iter: int = 18,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run complete Phase 3 benchmark, PR-AUC tuning, OOF calibration, and artifact export."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(cleaned_path)
    y = df[TARGET_COL].to_numpy(dtype=int)
    groups = df[GROUP_COL].to_numpy()
    drop_cols = [
        c for c in (
            TARGET_COL, RAW_TARGET_COL, GROUP_COL,
            "admission_type_desc", "discharge_disposition_desc", "admission_source_desc",
        ) if c in df.columns
    ]
    X = df.drop(columns=drop_cols)

    # 1. Strict patient-grouped train / untouched test split
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(gss.split(X, y, groups=groups))
    train_patients = set(groups[train_idx])
    test_patients = set(groups[test_idx])
    assert len(train_patients.intersection(test_patients)) == 0, "Patient leakage between train and test!"
    np.savez(SPLIT_INDICES_PATH, train_idx=train_idx, test_idx=test_idx)

    X_train, y_train, g_train = X.iloc[train_idx].reset_index(drop=True), y[train_idx], groups[train_idx]
    X_test, y_test = X.iloc[test_idx].reset_index(drop=True), y[test_idx]
    df_test_meta = df.iloc[test_idx].reset_index(drop=True)

    sgkf = StratifiedGroupKFold(n_splits=n_splits)
    folds = list(sgkf.split(X_train, y_train, groups=g_train))
    _assert_zero_group_overlap(g_train, folds)

    pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    print(
        f"Patient-grouped split: train={len(X_train):,} ({len(train_patients):,} patients, "
        f"{y_train.mean()*100:.2f}% pos) | test={len(X_test):,} ({len(test_patients):,} patients, "
        f"{y_test.mean()*100:.2f}% pos) | overlap=0 (train/test & all {n_splits} CV folds)",
        flush=True,
    )

    print("Engineering domain features once for CV benchmarking...", flush=True)
    fe_once = FeatureEngineer()
    X_train_eng = fe_once.fit_transform(X_train)
    X_test_eng = fe_once.transform(X_test)

    # 2. Baseline & candidate model comparison
    candidates = build_candidate_models(pos_weight=pos_weight)
    cv_summary: dict[str, dict[str, float]] = {}
    test_summary: dict[str, dict[str, Any]] = {}
    test_probs: dict[str, np.ndarray] = {}

    for name, sub_pipe in candidates.items():
        t0 = time.time()
        print(f"  -> Training {name} ({n_splits}-fold StratifiedGroupKFold)...", flush=True)
        aucs, aps, briers, eces = [], [], [], []
        for f_tr, f_va in folds:
            fold_pipe = clone(sub_pipe)
            fold_pipe.fit(X_train_eng.iloc[f_tr], y_train[f_tr])
            va_prob = fold_pipe.predict_proba(X_train_eng.iloc[f_va])[:, 1]
            aucs.append(roc_auc_score(y_train[f_va], va_prob))
            aps.append(average_precision_score(y_train[f_va], va_prob))
            briers.append(brier_score_loss(y_train[f_va], va_prob))
            eces.append(compute_ece(y_train[f_va], va_prob))

        cv_summary[name] = {
            "cv_roc_auc_mean": round(float(np.mean(aucs)), 4),
            "cv_roc_auc_std": round(float(np.std(aucs)), 4),
            "cv_pr_auc_mean": round(float(np.mean(aps)), 4),
            "cv_pr_auc_std": round(float(np.std(aps)), 4),
            "cv_brier_mean": round(float(np.mean(briers)), 4),
            "cv_ece_mean": round(float(np.mean(eces)), 4),
            "elapsed_sec": round(float(time.time() - t0), 1),
        }

        full_sub = clone(sub_pipe)
        full_sub.fit(X_train_eng, y_train)
        prob_test = full_sub.predict_proba(X_test_eng)[:, 1]
        test_probs[name] = prob_test

        th = find_optimal_thresholds(y_test, prob_test)
        m_top15 = compute_classification_metrics(y_test, prob_test, threshold=th["high_risk"])
        m_youden = compute_classification_metrics(y_test, prob_test, threshold=th["youden"])
        test_summary[name] = {
            "roc_auc": round(m_top15["roc_auc"], 4),
            "pr_auc": round(m_top15["pr_auc"], 4),
            "brier": round(m_top15["brier"], 4),
            "ece": round(compute_ece(y_test, prob_test), 4),
            "recall_at_top_10pct": round(m_top15["recall_at_top_10pct"], 4),
            "precision_at_top_10pct": round(m_top15["precision_at_top_10pct"], 4),
            "lift_at_top_10pct": round(m_top15["lift_at_top_10pct"], 4),
            "recall_at_top_15pct": round(m_top15["recall_at_top_15pct"], 4),
            "precision_at_top_15pct": round(m_top15["precision_at_top_15pct"], 4),
            "lift_at_top_15pct": round(m_top15["lift_at_top_15pct"], 4),
            "recall_at_top_20pct": round(m_top15["recall_at_top_20pct"], 4),
            "precision_at_top_20pct": round(m_top15["precision_at_top_20pct"], 4),
            "lift_at_top_20pct": round(m_top15["lift_at_top_20pct"], 4),
            "f1_at_youden": round(m_youden["f1"], 4),
            "recall_at_youden": round(m_youden["recall"], 4),
            "precision_at_youden": round(m_youden["precision"], 4),
            "thresholds": th,
        }
        print(
            f"  [{name:20s}] CV PR-AUC={cv_summary[name]['cv_pr_auc_mean']:.4f} | "
            f"ROC-AUC={cv_summary[name]['cv_roc_auc_mean']:.4f} (±{cv_summary[name]['cv_roc_auc_std']:.4f}) | "
            f"Brier={cv_summary[name]['cv_brier_mean']:.4f} | ECE={cv_summary[name]['cv_ece_mean']:.4f} | "
            f"Test AUC={test_summary[name]['roc_auc']:.4f} ({cv_summary[name]['elapsed_sec']}s)",
            flush=True,
        )

    # 3. Hyperparameter tuning optimizing PR-AUC (average_precision)
    tuned_sub, tuning_info = _tune_lightgbm_pr_auc(
        X_train_eng, y_train, folds, n_iter=tune_n_iter, random_state=random_state
    )

    # Compute out-of-fold predictions of tuned LightGBM strictly on train for leak-free calibration
    print("\nEvaluating tuned LightGBM OOF predictions & probability calibration (raw vs sigmoid vs isotonic)...", flush=True)
    oof_probs = np.zeros(len(y_train), dtype=float)
    aucs, aps = [], []
    for f_tr, f_va in folds:
        fold_pipe = clone(tuned_sub)
        fold_pipe.fit(X_train_eng.iloc[f_tr], y_train[f_tr])
        va_prob = fold_pipe.predict_proba(X_train_eng.iloc[f_va])[:, 1]
        oof_probs[f_va] = va_prob
        aucs.append(roc_auc_score(y_train[f_va], va_prob))
        aps.append(average_precision_score(y_train[f_va], va_prob))

    raw_test_prob = tuned_sub.predict_proba(X_test_eng)[:, 1]
    cv_summary["lightgbm_tuned"] = {
        "cv_roc_auc_mean": round(float(np.mean(aucs)), 4),
        "cv_roc_auc_std": round(float(np.std(aucs)), 4),
        "cv_pr_auc_mean": round(float(np.mean(aps)), 4),
        "cv_pr_auc_std": round(float(np.std(aps)), 4),
        "cv_brier_mean": round(float(brier_score_loss(y_train, oof_probs)), 4),
        "cv_ece_mean": round(float(compute_ece(y_train, oof_probs)), 4),
        "elapsed_sec": tuning_info["elapsed_sec"],
    }

    # 4. Fit & compare calibration methods strictly on OOF training predictions
    cal_comparison: dict[str, dict[str, float]] = {}
    fitted_cals: dict[str, Any] = {}
    cal_test_probs: dict[str, np.ndarray] = {}

    for method in ("none", "sigmoid", "isotonic"):
        cal = fit_calibrator(oof_probs, y_train, method=method)
        fitted_cals[method] = cal
        # Evaluate calibrator via nested OOF cross-check so isotonic cannot overfit OOF
        oof_cal = np.zeros(len(y_train), dtype=float)
        for f_tr, f_va in folds:
            c_fold = fit_calibrator(oof_probs[f_tr], y_train[f_tr], method=method)
            oof_cal[f_va] = apply_calibrator(c_fold, oof_probs[f_va])
        te_cal = apply_calibrator(cal, raw_test_prob)
        cal_test_probs[method] = te_cal
        cal_comparison[method] = {
            "oof_brier": round(float(brier_score_loss(y_train, oof_cal)), 5),
            "oof_ece": round(float(compute_ece(y_train, oof_cal)), 5),
            "test_brier": round(float(brier_score_loss(y_test, te_cal)), 5),
            "test_ece": round(float(compute_ece(y_test, te_cal)), 5),
            "test_roc_auc": round(float(roc_auc_score(y_test, te_cal)), 4),
            "test_pr_auc": round(float(average_precision_score(y_test, te_cal)), 4),
        }
        print(
            f"  [calibration={method:8s}] OOF Brier={cal_comparison[method]['oof_brier']:.5f} | "
            f"OOF ECE={cal_comparison[method]['oof_ece']:.5f} | "
            f"Test Brier={cal_comparison[method]['test_brier']:.5f} | "
            f"Test ECE={cal_comparison[method]['test_ece']:.5f}",
            flush=True,
        )

    # Pick calibrator with lowest OOF Brier score (tie-break by lower OOF ECE)
    best_cal_method = min(
        ("none", "sigmoid", "isotonic"),
        key=lambda m: (cal_comparison[m]["oof_brier"], cal_comparison[m]["oof_ece"]),
    )
    print(f"Selected calibration method: '{best_cal_method}'", flush=True)

    best_name = "lightgbm_tuned"
    best_prob = cal_test_probs[best_cal_method]
    test_probs[best_name] = best_prob

    th = find_optimal_thresholds(y_test, best_prob)
    m_top15 = compute_classification_metrics(y_test, best_prob, threshold=th["high_risk"])
    m_youden = compute_classification_metrics(y_test, best_prob, threshold=th["youden"])
    test_summary[best_name] = {
        "roc_auc": round(m_top15["roc_auc"], 4),
        "pr_auc": round(m_top15["pr_auc"], 4),
        "brier": round(m_top15["brier"], 4),
        "ece": round(compute_ece(y_test, best_prob), 4),
        "recall_at_top_10pct": round(m_top15["recall_at_top_10pct"], 4),
        "precision_at_top_10pct": round(m_top15["precision_at_top_10pct"], 4),
        "lift_at_top_10pct": round(m_top15["lift_at_top_10pct"], 4),
        "recall_at_top_15pct": round(m_top15["recall_at_top_15pct"], 4),
        "precision_at_top_15pct": round(m_top15["precision_at_top_15pct"], 4),
        "lift_at_top_15pct": round(m_top15["lift_at_top_15pct"], 4),
        "recall_at_top_20pct": round(m_top15["recall_at_top_20pct"], 4),
        "precision_at_top_20pct": round(m_top15["precision_at_top_20pct"], 4),
        "lift_at_top_20pct": round(m_top15["lift_at_top_20pct"], 4),
        "f1_at_youden": round(m_youden["f1"], 4),
        "recall_at_youden": round(m_youden["recall"], 4),
        "precision_at_youden": round(m_youden["precision"], 4),
        "thresholds": th,
    }

    # Wrap full raw->engineered->preprocessed->classifier->calibrator object
    raw_full_pipe = Pipeline(
        [
            ("fe", FeatureEngineer()),
            ("pre", tuned_sub.named_steps["pre"]),
            ("clf", tuned_sub.named_steps["clf"]),
        ]
    )
    final_model = CalibratedReadmissionModel(
        base_pipeline=raw_full_pipe,
        calibrator=fitted_cals[best_cal_method],
        method=best_cal_method,
    )
    joblib.dump(final_model, PIPELINE_PATH)
    print(f"\nSaved calibrated winning model '{best_name}' ({best_cal_method}) to {PIPELINE_PATH}", flush=True)

    # Justification table for cost ratios & recall targets
    threshold_table = compute_threshold_justification_table(y_test, best_prob)
    cost_default = simulate_cost_impact(y_test, best_prob, outreach_pct=15.0)

    # Save enriched scored test cohort (with native C++ TreeSHAP top-3 drivers) + CSV for dashboard
    risk_tier = np.where(
        best_prob >= th["high_risk"],
        "High",
        np.where(best_prob >= th["medium_risk"], "Medium", "Low"),
    )
    pre_step = tuned_sub.named_steps["pre"]
    clf_step = tuned_sub.named_steps["clf"]
    feat_names = list(pre_step.get_feature_names_out())
    pretty_names = np.array([prettify_feature_name(f) for f in feat_names])
    X_test_mat = pre_step.transform(X_test_eng)
    shap_vals = clf_step.predict(X_test_mat, pred_contrib=True)[:, :-1]
    top3_idx = np.argpartition(-np.abs(shap_vals), kth=3, axis=1)[:, :3]
    top3_strings = []
    for i in range(len(df_test_meta)):
        idxs = top3_idx[i]
        idxs = idxs[np.argsort(-np.abs(shap_vals[i, idxs]))]
        top3_strings.append(" | ".join(f"{pretty_names[j]} ({shap_vals[i, j]:+.2f})" for j in idxs))

    def _los_bucket(days: object) -> str:
        d = int(days)
        if d <= 2:
            return "1-2 days"
        if d <= 4:
            return "3-4 days"
        if d <= 7:
            return "5-7 days"
        if d <= 10:
            return "8-10 days"
        return "11-14 days"

    test_scored = df_test_meta.copy()
    test_scored["patient_key"] = [f"PT-{int(p)}-{i+1}" for i, p in enumerate(test_scored[GROUP_COL])]
    test_scored["diag_1_group"] = test_scored["diag_1"].apply(map_icd9_group)
    test_scored["discharge_group"] = test_scored["discharge_disposition_id"].apply(map_discharge_group)
    test_scored["admission_type_group"] = test_scored["admission_type_id"].apply(map_admission_type_group)
    test_scored["los_bucket"] = test_scored["time_in_hospital"].apply(_los_bucket)
    test_scored[TARGET_COL] = y_test
    test_scored["pred_prob"] = best_prob.astype(float)
    test_scored["pred_prob_uncalibrated"] = raw_test_prob.astype(float)
    test_scored["risk_pct"] = np.round(best_prob * 100.0, 1)
    test_scored["risk_tier"] = risk_tier
    test_scored["top_3_drivers"] = top3_strings
    test_scored.to_parquet(TEST_SCORED_PATH, index=False)

    csv_cols = [
        c for c in [
            "patient_key", GROUP_COL, "age", "gender", "race", "diag_1_group",
            "discharge_group", "discharge_disposition_desc", "admission_type_group",
            "time_in_hospital", "los_bucket", "number_inpatient", "number_emergency",
            "number_outpatient", "num_medications", "number_diagnoses", "A1Cresult",
            "insulin", "change", "risk_pct", "risk_tier", TARGET_COL, "top_3_drivers",
        ] if c in test_scored.columns
    ]
    test_scored[csv_cols].sort_values("risk_pct", ascending=False).to_csv(
        PROCESSED_DIR / "scored_patients.csv", index=False
    )

    # Subgroup fairness audit + 2x3 distribution figure
    fairness_df = compute_subgroup_fairness(
        df_test_meta,
        y_test,
        best_prob,
        threshold=th["high_risk"],
        group_cols=("race", "gender", "age"),
        min_count=100,
    )
    fairness_df.to_csv(FAIRNESS_PATH, index=False)
    fair_dist_path = generate_fairness_distribution_figure(test_scored, fairness_df, threshold=th["high_risk"])
    print(f"Saved enriched scored pool CSV and fairness distribution figure ({fair_dist_path.name}).", flush=True)

    # Save evaluation figures (show uncalibrated vs calibrated curve!)
    eval_figs = generate_evaluation_figures(
        test_probs,
        y_test,
        best_name,
        th["high_risk"],
        fairness_df,
        uncalibrated_best_prob=raw_test_prob,
        calibration_method=best_cal_method,
    )
    print(f"Saved {len(eval_figs)} evaluation figures.", flush=True)

    feature_names = list(tuned_sub.named_steps["pre"].get_feature_names_out())
    artifact: dict[str, Any] = {
        "best_model": best_name,
        "calibration_method": best_cal_method,
        "split": {
            "strategy": "GroupShuffleSplit (80/20) + StratifiedGroupKFold(5) on patient_nbr",
            "patient_overlap_train_test": 0,
            "patient_overlap_cv_folds": 0,
            "train_encounters": int(len(X_train)),
            "train_patients": int(len(train_patients)),
            "train_positive_rate": round(float(y_train.mean()), 4),
            "test_encounters": int(len(X_test)),
            "test_patients": int(len(test_patients)),
            "test_positive_rate": round(float(y_test.mean()), 4),
        },
        "n_engineered_transformed_features": len(feature_names),
        "tuning_summary": tuning_info,
        "calibration_comparison": cal_comparison,
        "cv_results": cv_summary,
        "test_results": test_summary,
        "best_model_thresholds": th,
        "threshold_justification_table": threshold_table,
        "best_model_metrics_high_risk_tier": m_top15,
        "best_model_metrics_youden": m_youden,
        "default_cost_impact_top15pct": cost_default,
        "feature_names_sample": feature_names[:30],
    }
    METRICS_PATH.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    print(f"Saved metrics and metadata to {METRICS_PATH}", flush=True)
    return artifact


if __name__ == "__main__":
    run_training()
