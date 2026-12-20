"""Evaluation metrics, threshold optimization, cost-impact analysis, fairness audit, and plots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute threshold-independent and threshold-specific binary metrics."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    y_pred = (y_prob >= threshold).astype(int)

    metrics = {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "positive_rate_pred": float(y_pred.mean()),
    }

    # Specificity
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    metrics["specificity"] = float(tn / (tn + fp)) if (tn + fp) else 0.0
    metrics["tp"] = int(tp)
    metrics["fp"] = int(fp)
    metrics["tn"] = int(tn)
    metrics["fn"] = int(fn)

    # Operational capture rates (Recall @ Top K% highest-risk discharges)
    order = np.argsort(-y_prob)
    total_pos = max(int(y_true.sum()), 1)
    for pct in (10, 15, 20):
        k = max(int(len(y_true) * pct / 100), 1)
        captured = int(y_true[order[:k]].sum())
        metrics[f"recall_at_top_{pct}pct"] = float(captured / total_pos)
        metrics[f"precision_at_top_{pct}pct"] = float(captured / k)
        metrics[f"lift_at_top_{pct}pct"] = float((captured / k) / max(y_true.mean(), 1e-9))

    return metrics


def find_optimal_thresholds(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Identify clinically meaningful probability thresholds (F1, Youden, High/Medium tiers)."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)

    fpr, tpr, roc_thresh = roc_curve(y_true, y_prob)
    youden_idx = int(np.argmax(tpr - fpr))
    youden_t = float(np.clip(roc_thresh[youden_idx], 0.01, 0.99))

    prec, rec, pr_thresh = precision_recall_curve(y_true, y_prob)
    f1s = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-9)
    f1_idx = int(np.argmax(f1s))
    f1_t = float(np.clip(pr_thresh[f1_idx], 0.01, 0.99))

    # Tier cutoffs based on operational risk percentiles (top 15% = High, next 25% = Medium)
    high_t = float(np.quantile(y_prob, 0.85))
    medium_t = float(np.quantile(y_prob, 0.60))

    return {
        "youden": round(youden_t, 4),
        "best_f1": round(f1_t, 4),
        "high_risk": round(high_t, 4),
        "medium_risk": round(medium_t, 4),
    }


def simulate_cost_impact(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    outreach_pct: float = 15.0,
    readmission_cost: float = 15000.0,
    intervention_cost: float = 350.0,
    effectiveness: float = 0.25,
) -> dict[str, float]:
    """Estimate financial impact of targeting top `outreach_pct`% highest-risk discharges."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    n_total = len(y_true)
    k = max(int(round(n_total * outreach_pct / 100.0)), 1)

    order = np.argsort(-y_prob)
    top_idx = order[:k]
    true_pos_reached = int(y_true[top_idx].sum())
    total_pos = max(int(y_true.sum()), 1)

    prevented_readmissions = true_pos_reached * effectiveness
    gross_savings = prevented_readmissions * readmission_cost
    program_cost = k * intervention_cost
    net_savings = gross_savings - program_cost
    roi = (net_savings / program_cost) if program_cost > 0 else 0.0

    # Random targeting baseline for comparison
    random_tp = total_pos * (k / n_total)
    random_net = (random_tp * effectiveness * readmission_cost) - program_cost

    return {
        "patients_targeted": int(k),
        "outreach_pct": float(outreach_pct),
        "true_readmissions_reached": int(true_pos_reached),
        "recall_captured": float(true_pos_reached / total_pos),
        "prevented_readmissions": float(prevented_readmissions),
        "gross_savings": float(gross_savings),
        "program_cost": float(program_cost),
        "net_savings": float(net_savings),
        "roi": float(roi),
        "random_baseline_net_savings": float(random_net),
        "incremental_savings_vs_random": float(net_savings - random_net),
    }


def compute_subgroup_fairness(
    df_meta: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    group_cols: tuple[str, ...] = ("race", "gender", "age"),
    min_count: int = 100,
) -> pd.DataFrame:
    """Compute ROC-AUC, PR-AUC, base rate, predicted flag rate, and recall by demographic group."""
    rows: list[dict[str, Any]] = []
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)

    for col in group_cols:
        if col not in df_meta.columns:
            continue
        series = df_meta[col].fillna("Unknown").astype(str)
        for val, idx in series.groupby(series).groups.items():
            pos_idx = df_meta.index.get_indexer(idx)
            n = len(pos_idx)
            if n < min_count:
                continue
            yt = y_true[pos_idx]
            yp = y_prob[pos_idx]
            yhat = y_pred[pos_idx]
            auc = float(roc_auc_score(yt, yp)) if len(np.unique(yt)) > 1 else np.nan
            ap = float(average_precision_score(yt, yp)) if len(np.unique(yt)) > 1 else np.nan
            rec = float(recall_score(yt, yhat, zero_division=0))
            prec = float(precision_score(yt, yhat, zero_division=0))
            tn, fp, fn, tp = confusion_matrix(yt, yhat, labels=[0, 1]).ravel()
            fpr = float(fp / (fp + tn)) if (fp + tn) else 0.0
            rows.append(
                {
                    "attribute": col,
                    "group": val,
                    "count": int(n),
                    "base_readmit_rate": round(float(yt.mean()), 4),
                    "mean_pred_prob": round(float(yp.mean()), 4),
                    "pred_p25": round(float(np.quantile(yp, 0.25)), 4),
                    "pred_median": round(float(np.median(yp)), 4),
                    "pred_p75": round(float(np.quantile(yp, 0.75)), 4),
                    "pred_p90": round(float(np.quantile(yp, 0.90)), 4),
                    "flagged_rate": round(float(yhat.mean()), 4),
                    "roc_auc": round(auc, 4) if not np.isnan(auc) else None,
                    "pr_auc": round(ap, 4) if not np.isnan(ap) else None,
                    "recall": round(rec, 4),
                    "precision": round(prec, 4),
                    "fpr": round(fpr, 4),
                    "calibration_gap": round(float(yp.mean() - yt.mean()), 4),
                }
            )
    return pd.DataFrame(rows)


def generate_fairness_distribution_figure(
    df_scored: pd.DataFrame,
    fairness_df: pd.DataFrame,
    threshold: float,
    figures_dir: Path = FIGURES_DIR,
) -> Path:
    """Create 2x3 fairness dashboard figure comparing predicted-risk distributions and metrics
    across gender, race, and age subgroups."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="deep")

    fig, axes = plt.subplots(2, 3, figsize=(16.0, 8.8))
    specs = [
        ("gender", "Gender", ["Female", "Male"]),
        ("race", "Race", ["AfricanAmerican", "Asian", "Caucasian", "Hispanic", "Other", "Unknown"]),
        (
            "age",
            "Age Bin",
            ["[10-20)", "[20-30)", "[30-40)", "[40-50)", "[50-60)", "[60-70)", "[70-80)", "[80-90)", "[90-100)"],
        ),
    ]

    for col_idx, (attr, title, order) in enumerate(specs):
        sub_f = fairness_df[fairness_df["attribute"] == attr].copy()
        valid_groups = [g for g in order if g in set(sub_f["group"])]
        sub_df = df_scored[df_scored[attr].isin(valid_groups)].copy()
        sub_df["pred_pct"] = sub_df["pred_prob"] * 100.0

        # Top row: Predicted risk distribution (boxplot without extreme outlier clutter, p90 marker)
        ax_top = axes[0, col_idx]
        sns.boxplot(
            data=sub_df,
            x=attr,
            y="pred_pct",
            order=valid_groups,
            showfliers=False,
            color="#93c5fd",
            linewidth=1.1,
            ax=ax_top,
        )
        p90s = [float(sub_f.loc[sub_f["group"] == g, "pred_p90"].iloc[0] * 100.0) for g in valid_groups]
        ax_top.scatter(range(len(valid_groups)), p90s, color="#dc2626", zorder=5, s=28, label="90th percentile")
        ax_top.axhline(threshold * 100.0, color="#dc2626", linestyle="--", linewidth=1.1, label=f"High-Risk ({threshold*100:.1f}%)")
        ax_top.set_title(f"Predicted Risk Distribution by {title}", fontsize=11, fontweight="bold")
        ax_top.set_ylabel("Predicted 30-Day Risk (%)" if col_idx == 0 else "")
        ax_top.set_xlabel("")
        ax_top.tick_params(axis="x", rotation=32 if attr != "gender" else 0, labelsize=8.5)
        ax_top.set_ylim(0, max(max(p90s) * 1.15, 28))
        if col_idx == 0:
            ax_top.legend(fontsize=8, loc="upper right")

        # Bottom row: ROC-AUC, Recall, and FPR side-by-side
        ax_bot = axes[1, col_idx]
        sub_f = sub_f.set_index("group").reindex(valid_groups).reset_index()
        x = np.arange(len(valid_groups))
        w = 0.27
        ax_bot.bar(x - w, sub_f["roc_auc"].fillna(0), width=w, label="ROC-AUC", color="#1e3a5f")
        ax_bot.bar(x, sub_f["recall"].fillna(0), width=w, label=f"Recall (@t={threshold:.2f})", color="#0d9488")
        ax_bot.bar(x + w, sub_f["fpr"].fillna(0), width=w, label="False Pos. Rate", color="#d97706")
        ax_bot.set_xticks(x)
        ax_bot.set_xticklabels(valid_groups, rotation=32 if attr != "gender" else 0, ha="right" if attr != "gender" else "center", fontsize=8.5)
        ax_bot.set_ylim(0, 1.0)
        ax_bot.set_title(f"Performance & Error Rates by {title}", fontsize=11, fontweight="bold")
        ax_bot.set_ylabel("Metric Value" if col_idx == 0 else "")
        if col_idx == 0:
            ax_bot.legend(fontsize=8, loc="upper right")

    fig.suptitle("Subgroup Fairness Audit — Predicted-Risk Distributions & Performance (Held-Out Test Set)", fontsize=13.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    out_path = figures_dir / "fairness_risk_distributions.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def generate_evaluation_figures(
    model_probs: dict[str, np.ndarray],
    y_test: np.ndarray,
    best_model_name: str,
    threshold: float,
    fairness_df: pd.DataFrame,
    figures_dir: Path = FIGURES_DIR,
    uncalibrated_best_prob: np.ndarray | None = None,
    calibration_method: str = "none",
) -> list[Path]:
    """Generate ROC, PR, calibration, confusion matrix, lift/cost, and fairness plots."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="deep")
    saved: list[Path] = []
    best_prob = model_probs[best_model_name]

    # 1. ROC & PR Curves across all models
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.0))
    for name, prob in model_probs.items():
        fpr, tpr, _ = roc_curve(y_test, prob)
        auc = roc_auc_score(y_test, prob)
        lw = 2.5 if name == best_model_name else 1.4
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})", linewidth=lw)

        prec, rec, _ = precision_recall_curve(y_test, prob)
        ap = average_precision_score(y_test, prob)
        axes[1].plot(rec, prec, label=f"{name} (AP={ap:.3f})", linewidth=lw)

    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.6)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].set_title("ROC Curve — Held-Out Patient Test Set")
    axes[0].legend(fontsize=8.5, loc="lower right")

    base_rate = float(np.mean(y_test))
    axes[1].axhline(base_rate, color="k", linestyle="--", linewidth=1, alpha=0.6, label=f"Baseline ({base_rate:.3f})")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall Curve — Held-Out Test Set")
    axes[1].legend(fontsize=8.5, loc="upper right")

    fig.tight_layout()
    p = figures_dir / "eval_roc_pr_curves.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved.append(p)

    # 2. Calibration curve (before vs after calibration) & Confusion Matrix for best model
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6))
    prob_true, prob_pred = calibration_curve(y_test, best_prob, n_bins=10, strategy="quantile")
    brier = brier_score_loss(y_test, best_prob)
    cal_lbl = f"Calibrated ({calibration_method})" if calibration_method != "none" else "Final"
    axes[0].plot(
        prob_pred,
        prob_true,
        "o-",
        color="#1f77b4",
        linewidth=2.2,
        label=f"{cal_lbl} {best_model_name} (Brier={brier:.4f})",
    )
    lim = max(float(prob_true.max()), float(prob_pred.max()), 0.35)
    if uncalibrated_best_prob is not None and calibration_method != "none":
        u_true, u_pred = calibration_curve(y_test, uncalibrated_best_prob, n_bins=10, strategy="quantile")
        u_brier = brier_score_loss(y_test, uncalibrated_best_prob)
        axes[0].plot(
            u_pred,
            u_true,
            "s--",
            color="#f58518",
            alpha=0.85,
            linewidth=1.5,
            label=f"Uncalibrated (Brier={u_brier:.4f})",
        )
        lim = max(lim, float(u_true.max()), float(u_pred.max()))
    lim *= 1.1
    axes[0].plot([0, lim], [0, lim], "k--", linewidth=1, label="Perfect calibration")
    axes[0].set_xlim(0, lim)
    axes[0].set_ylim(0, lim)
    axes[0].set_xlabel("Mean Predicted Probability")
    axes[0].set_ylabel("Observed Readmission Rate")
    axes[0].set_title("Calibration Plot (Quantile Bins)")
    axes[0].legend(fontsize=8.5)

    y_pred = (best_prob >= threshold).astype(int)
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(
        cm,
        annot=True,
        fmt=",d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Pred: No", "Pred: <30d"],
        yticklabels=["Actual: No", "Actual: <30d"],
        ax=axes[1],
    )
    axes[1].set_title(f"Confusion Matrix ({best_model_name} @ t={threshold:.3f})")
    fig.tight_layout()
    p = figures_dir / "eval_calibration_confusion.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved.append(p)

    # 3. Cumulative Gains / Lift & Net Savings Curve
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    order = np.argsort(-best_prob)
    cum_pos = np.cumsum(y_test[order]) / max(y_test.sum(), 1)
    frac = np.arange(1, len(y_test) + 1) / len(y_test)
    axes[0].plot(frac * 100, cum_pos * 100, color="#1f77b4", linewidth=2.2, label=best_model_name)
    axes[0].plot([0, 100], [0, 100], "k--", linewidth=1, label="Random targeting")
    for kpct in (15, 20):
        idx = int(len(frac) * kpct / 100) - 1
        axes[0].scatter([kpct], [cum_pos[idx] * 100], color="#e45756", zorder=5)
        axes[0].annotate(
            f"Top {kpct}%: {cum_pos[idx]*100:.1f}%",
            xy=(kpct, cum_pos[idx] * 100),
            xytext=(kpct + 4, cum_pos[idx] * 100 - 6),
            fontsize=8.5,
        )
    axes[0].set_xlabel("% of Discharged Patients Targeted (Highest Risk First)")
    axes[0].set_ylabel("% of 30-Day Readmissions Captured")
    axes[0].set_title("Cumulative Gains Curve")
    axes[0].legend(fontsize=8.5)

    pcts = np.linspace(2, 60, 30)
    net_savings = [simulate_cost_impact(y_test, best_prob, outreach_pct=float(pc))["net_savings"] / 1e6 for pc in pcts]
    rand_savings = [
        simulate_cost_impact(y_test, best_prob, outreach_pct=float(pc))["random_baseline_net_savings"] / 1e6
        for pc in pcts
    ]
    axes[1].plot(pcts, net_savings, color="#2ca02c", linewidth=2.2, label="Model-guided outreach")
    axes[1].plot(pcts, rand_savings, "k--", linewidth=1.2, label="Random outreach")
    axes[1].axhline(0, color="#888", linewidth=0.8)
    axes[1].set_xlabel("Outreach Capacity (% of Discharges)")
    axes[1].set_ylabel("Estimated Net Savings ($M on Test Cohort)")
    axes[1].set_title("Cost-Impact Curve (USD 15k Readmit / 350 Bundle / 25% Eff.)", fontsize=10.5)
    axes[1].legend(fontsize=8.5)
    fig.tight_layout()
    p = figures_dir / "eval_gains_cost_curve.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved.append(p)

    # 4. Subgroup fairness (ROC-AUC and Readmit Rate across race & gender)
    if not fairness_df.empty:
        fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
        for ax, attr, title in [
            (axes[0], "race", "Performance by Race Subgroup"),
            (axes[1], "age", "Performance by Age Subgroup"),
        ]:
            sub = fairness_df[fairness_df["attribute"] == attr].copy()
            if sub.empty:
                continue
            x = np.arange(len(sub))
            w = 0.36
            ax.bar(x - w / 2, sub["roc_auc"].fillna(0), width=w, label="ROC-AUC", color="#4c78a8")
            ax.bar(x + w / 2, sub["recall"].fillna(0), width=w, label=f"Recall (@t={threshold:.2f})", color="#f58518")
            ax.set_xticks(x)
            ax.set_xticklabels(sub["group"], rotation=35, ha="right", fontsize=8)
            ax.set_ylim(0, 1.0)
            ax.set_title(title)
            ax.legend(fontsize=8)
        fig.tight_layout()
        p = figures_dir / "eval_subgroup_fairness.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        saved.append(p)

    return saved
