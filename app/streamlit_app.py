"""Interactive 5-Tab Streamlit Dashboard — Hospital 30-Day Readmission Risk System.

Tabs:
1. Overview (Administrator View) — KPIs, ROI simulator, tier & clinical rate breakdowns
2. High-Risk Patient List (Clinician View) — filterable queue with top 3 SHAP drivers & CSV export
3. Patient Detail — pick a patient, inspect gauge, SHAP waterfall, history & rule-based actions
4. Model Insights — comparison, calibration, live threshold + confusion matrix, SHAP & fairness
5. What-If Tool — edit a patient's inputs to compare simulated vs. baseline risk
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.components.charts import (
    cost_curve_chart,
    global_shap_bar_chart,
    interactive_confusion_matrix_chart,
    local_shap_bar_chart,
    local_shap_waterfall_chart,
    readmission_rate_by_group_chart,
    risk_distribution_chart,
    risk_gauge_chart,
    subgroup_risk_distribution_chart,
    tier_distribution_donut_chart,
    tier_lift_chart,
)
from app.components.patient_form import render_patient_form
from src.evaluate import compute_classification_metrics, simulate_cost_impact
from src.predict import load_artifacts, predict_readmission_risk

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
MODEL_CARD_PATH = PROJECT_ROOT / "reports" / "model_card.md"
EXPLAIN_REPORT_PATH = PROJECT_ROOT / "reports" / "explainability_and_fairness.md"

AGE_ORDER = [
    "[0-10)", "[10-20)", "[20-30)", "[30-40)", "[40-50)",
    "[50-60)", "[60-70)", "[70-80)", "[80-90)", "[90-100)",
]
LOS_ORDER = ["1-2 days", "3-4 days", "5-7 days", "8-10 days", "11-14 days"]

st.set_page_config(
    page_title="Hospital Readmission Risk System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean, healthcare-appropriate styling (navy, teal, soft slate)
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.25rem; padding-bottom: 2.2rem; }
    h1, h2, h3 { color: #1e3a5f; }
    .badge-high {
        display:inline-block; background:#fee2e2; color:#991b1b; border:1px solid #fecaca;
        font-weight:700; padding:0.25rem 0.8rem; border-radius:999px; font-size:0.88rem;
    }
    .badge-medium {
        display:inline-block; background:#fef3c7; color:#92400e; border:1px solid #fde68a;
        font-weight:700; padding:0.25rem 0.8rem; border-radius:999px; font-size:0.88rem;
    }
    .badge-low {
        display:inline-block; background:#ccfbf1; color:#115e59; border:1px solid #99f6e4;
        font-weight:700; padding:0.25rem 0.8rem; border-radius:999px; font-size:0.88rem;
    }
    .history-box {
        background:#f8fafc; border:1px solid #e2e8f0; border-radius:10px;
        padding:0.9rem 1.1rem; font-size:0.93rem;
    }
    div[data-testid="stMetric"] {
        background:#f8fafc; border:1px solid #e2e8f0; border-radius:10px;
        padding:0.75rem 0.9rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading trained readmission pipeline...")
def get_model_bundle():
    return load_artifacts()


@st.cache_data(show_spinner="Loading held-out scored patient pool...")
def get_dashboard_data():
    test_scored = pd.read_parquet(PROCESSED_DIR / "test_scored.parquet")
    cleaning_report = json.loads((PROCESSED_DIR / "cleaning_report.json").read_text(encoding="utf-8"))
    fairness_df = pd.read_csv(PROCESSED_DIR / "subgroup_fairness.csv")
    shap_path = PROCESSED_DIR / "shap_importance.csv"
    shap_df = pd.read_csv(shap_path) if shap_path.exists() else pd.DataFrame()
    return test_scored, cleaning_report, fairness_df, shap_df


try:
    pipe, metrics = get_model_bundle()
    test_scored, cleaning_report, fairness_df, shap_df = get_dashboard_data()
except Exception as exc:
    st.error(
        f"Model artifacts not found or incomplete: {exc}\n\n"
        "Run `python -m src.data_prep`, `python -m src.train`, and `python -m src.explain` first."
    )
    st.stop()

thresholds = metrics["best_model_thresholds"]
high_t = float(thresholds["high_risk"])
med_t = float(thresholds["medium_risk"])
best_model = metrics["best_model"]
best_test = metrics["test_results"][best_model]
cal_method = metrics.get("calibration_method", "none")

# Sidebar summary & global model status
with st.sidebar:
    st.title("🏥 Readmission Risk")
    st.caption("UCI Diabetes 130-US Hospitals (1999–2008)")
    st.divider()
    st.markdown(f"**Model:** `{best_model}`")
    st.markdown(f"**Calibration:** `{cal_method}`")
    st.markdown(f"**Test ROC-AUC:** `{best_test['roc_auc']:.3f}`")
    st.markdown(f"**Test PR-AUC:** `{best_test['pr_auc']:.3f}`")
    st.markdown(f"**Test Brier:** `{best_test['brier']:.4f}`")
    if "ece" in best_test:
        st.markdown(f"**Test ECE:** `{best_test['ece']:.4f}`")
    st.markdown("**Patient Overlap:** `0` *(group split)*")
    st.divider()
    st.markdown("**Operational Risk Tiers**")
    st.markdown(f"- 🔴 **High:** ≥ `{high_t*100:.1f}%` *(top 15%)*")
    st.markdown(f"- 🟡 **Medium:** `{med_t*100:.1f}%`–`{high_t*100:.1f}%`")
    st.markdown(f"- 🟢 **Low:** < `{med_t*100:.1f}%`")
    st.divider()
    st.caption(
        "Decision-support prototype built on real, non-synthetic EHR encounters. "
        "Designed for care-management triage — never autonomous discharge decisions."
    )

st.title("Hospital 30-Day Readmission Risk Prediction System")
st.caption(
    "Administrator prioritization, clinician discharge lists, individual SHAP explanations, "
    "and fairness monitoring on the untouched patient-grouped test cohort."
)

tab_overview, tab_queue, tab_detail, tab_insights, tab_whatif = st.tabs(
    [
        "📊 Overview",
        "🚨 High-Risk Patient List",
        "🩺 Patient Detail",
        "📈 Model Insights",
        "🧪 What-If Tool",
    ]
)

# ===========================================================================
# TAB 1: OVERVIEW (ADMINISTRATOR VIEW)
# ===========================================================================
with tab_overview:
    y_true = test_scored["readmit_30d"].to_numpy()
    y_prob = test_scored["pred_prob"].to_numpy()
    n_patients_pool = len(test_scored)
    pct_high = float((test_scored["risk_tier"] == "High").mean() * 100.0)

    st.subheader("Intervention Targeting & Cost-Savings Parameters")
    c_p1, c_p2, c_p3, c_p4 = st.columns(4)
    outreach_pct = c_p1.slider(
        "Target Top-N% Highest-Risk",
        min_value=5,
        max_value=50,
        value=15,
        step=5,
        help="Percentage of discharged patients enrolled in Transitional Care Management (TCM).",
    )
    readmit_cost = c_p2.number_input(
        "Cost per Readmission ($)",
        min_value=5000,
        max_value=40000,
        value=15000,
        step=1000,
        help="Average direct hospital cost or reimbursement penalty per 30-day readmission.",
    )
    bundle_cost = c_p3.number_input(
        "Follow-Up Cost / Patient ($)",
        min_value=50,
        max_value=2000,
        value=350,
        step=50,
        help="Cost of TCM bundle (calls, pharmacist review, early clinic visit) per targeted patient.",
    )
    effectiveness = c_p4.slider(
        "Preventable Share (%)",
        min_value=5,
        max_value=50,
        value=25,
        step=5,
        help="Estimated % of true readmissions prevented by timely transitional care.",
    ) / 100.0

    sim = simulate_cost_impact(y_true, y_prob, outreach_pct, readmit_cost, bundle_cost, effectiveness)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Total Discharges (Test Pool)",
        f"{n_patients_pool:,}",
        f"{test_scored['patient_nbr'].nunique():,} unique patients",
        help="Held-out patient-grouped test cohort with zero overlap against training.",
    )
    k2.metric(
        "% High-Risk Patients",
        f"{pct_high:.1f}%",
        f"{int((test_scored['risk_tier']=='High').sum()):,} patients ≥ {high_t*100:.1f}%",
        help="Share of discharges placed in the High-Risk tier (top 15% cutoff).",
    )
    k3.metric(
        "Expected Readmissions Avoided",
        f"{sim['prevented_readmissions']:.1f}",
        f"{sim['recall_captured']*100:.1f}% of all <30d readmits reached",
        help=f"If the top {outreach_pct}% ({sim['patients_targeted']:,} patients) are targeted at {effectiveness*100:.0f}% effectiveness.",
    )
    k4.metric(
        "Estimated Net Cost Savings",
        f"${sim['net_savings']:,.0f}",
        f"{sim['roi']*100:.0f}% ROI (+${sim['incremental_savings_vs_random']:,.0f} vs random)",
        help="Gross avoided readmission costs minus total follow-up program cost.",
    )

    r1_a, r1_b = st.columns([1.0, 1.2])
    with r1_a:
        st.plotly_chart(tier_distribution_donut_chart(test_scored), width="stretch")
    with r1_b:
        st.plotly_chart(tier_lift_chart(test_scored), width="stretch")

    r2_a, r2_b = st.columns(2)
    with r2_a:
        st.plotly_chart(risk_distribution_chart(test_scored, high_t, med_t), width="stretch")
    with r2_b:
        st.plotly_chart(
            cost_curve_chart(y_true, y_prob, outreach_pct, readmit_cost, bundle_cost, effectiveness),
            width="stretch",
        )

    st.divider()
    st.subheader("Observed 30-Day Readmission Rate by Clinical Segment")
    b1, b2 = st.columns(2)
    with b1:
        st.plotly_chart(
            readmission_rate_by_group_chart(
                test_scored, "age", "Readmission Rate by Age Group", order=AGE_ORDER
            ),
            width="stretch",
        )
        st.plotly_chart(
            readmission_rate_by_group_chart(
                test_scored, "discharge_group", "Readmission Rate by Discharge Disposition", horizontal=True
            ),
            width="stretch",
        )
    with b2:
        st.plotly_chart(
            readmission_rate_by_group_chart(
                test_scored, "diag_1_group", "Readmission Rate by Primary Diagnosis Group", horizontal=True
            ),
            width="stretch",
        )
        st.plotly_chart(
            readmission_rate_by_group_chart(
                test_scored, "los_bucket", "Readmission Rate by Length of Stay", order=LOS_ORDER
            ),
            width="stretch",
        )

# ===========================================================================
# TAB 2: HIGH-RISK PATIENT LIST (CLINICIAN VIEW)
# ===========================================================================
with tab_queue:
    st.subheader("Prioritized Discharge Queue — Clinician View")
    st.caption(
        "Filter and sort held-out patients by risk tier, demographics, primary diagnosis, and discharge disposition. "
        "Click column headers to re-sort or export the queue as CSV."
    )

    f1, f2, f3, f4, f5 = st.columns([1.0, 1.0, 1.2, 1.2, 1.1])
    tier_filter = f1.multiselect("Risk Tier", ["High", "Medium", "Low"], default=["High"], key="q_tier")
    age_opts = [a for a in AGE_ORDER if a in set(test_scored["age"].dropna())]
    age_filter = f2.multiselect("Age Group", age_opts, default=[], key="q_age")
    dx_opts = sorted(test_scored["diag_1_group"].dropna().unique().tolist())
    dx_filter = f3.multiselect("Primary Diagnosis", dx_opts, default=[], key="q_dx")
    disp_opts = sorted(test_scored["discharge_group"].dropna().unique().tolist())
    disp_filter = f4.multiselect("Discharge Disposition", disp_opts, default=[], key="q_disp")
    top_n = f5.slider("Show top N patients", min_value=10, max_value=500, value=100, step=10, key="q_topn")

    queue = test_scored.copy()
    if tier_filter:
        queue = queue[queue["risk_tier"].isin(tier_filter)]
    if age_filter:
        queue = queue[queue["age"].isin(age_filter)]
    if dx_filter:
        queue = queue[queue["diag_1_group"].isin(dx_filter)]
    if disp_filter:
        queue = queue[queue["discharge_group"].isin(disp_filter)]

    queue = queue.sort_values("pred_prob", ascending=False)
    st.markdown(f"**Matching patients:** `{len(queue):,}` &nbsp;|&nbsp; Showing top **`{min(top_n, len(queue)):,}`** sorted by risk score.")

    display_map = {
        "patient_key": "Patient ID",
        "age": "Age",
        "diag_1_group": "Primary Diagnosis",
        "discharge_group": "Discharge",
        "risk_pct": "Risk Score (%)",
        "risk_tier": "Risk Tier",
        "top_3_drivers": "Top 3 Risk Drivers (SHAP log-odds)",
        "number_inpatient": "Prior Inp (1y)",
        "time_in_hospital": "LOS (d)",
        "readmit_30d": "Actual <30d",
    }
    cols_keep = [c for c in display_map if c in queue.columns]
    queue_disp = queue[cols_keep].head(top_n).rename(columns=display_map)

    st.dataframe(
        queue_disp,
        width="stretch",
        hide_index=True,
        column_config={
            "Risk Score (%)": st.column_config.ProgressColumn(
                "Risk Score (%)",
                min_value=0.0,
                max_value=75.0,
                format="%.1f%%",
                help="Predicted probability of 30-day readmission.",
            ),
            "Top 3 Risk Drivers (SHAP log-odds)": st.column_config.TextColumn(
                "Top 3 Risk Drivers (SHAP log-odds)",
                width="large",
            ),
        },
    )

    csv_bytes = queue[cols_keep].head(top_n).to_csv(index=False).encode("utf-8")
    st.download_button(
        f"⬇️ Export Top {min(top_n, len(queue))} Patients (CSV)",
        data=csv_bytes,
        file_name="prioritized_high_risk_patients.csv",
        mime="text/csv",
    )

# ===========================================================================
# TAB 3: PATIENT DETAIL
# ===========================================================================
with tab_detail:
    st.subheader("Individual Patient Risk & Care Plan")
    st.caption("Select a patient encounter from the held-out pool (highest-risk listed first).")

    pool_sorted = test_scored.sort_values("pred_prob", ascending=False).head(300).reset_index(drop=True)
    option_labels = [
        f"{r.patient_key}  |  {r.risk_tier} ({r.risk_pct:.1f}%)  |  {r.age}  |  {r.diag_1_group}"
        for r in pool_sorted.itertuples()
    ]
    selected_idx = st.selectbox(
        "Pick a patient encounter (top 300 highest-risk shown for rapid triage)",
        range(len(option_labels)),
        format_func=lambda i: option_labels[i],
        index=0,
    )
    selected_row = pool_sorted.iloc[selected_idx].to_dict()
    st.session_state["selected_patient_dict"] = selected_row

    # Live SHAP explanation & rule-based care actions
    detail_res = predict_readmission_risk(selected_row, pipe=pipe, metrics=metrics, include_shap=True, top_n_drivers=8)
    tier = detail_res["risk_tier"]
    badge_cls = f"badge-{tier.lower()}"

    left_d, right_d = st.columns([1.0, 1.35])
    with left_d:
        st.markdown(f'<span class="{badge_cls}">{tier.upper()} RISK TIER</span>', unsafe_allow_html=True)
        st.plotly_chart(risk_gauge_chart(detail_res["probability"], thresholds), width="stretch")

        actual_txt = "Readmitted <30d (1)" if int(selected_row["readmit_30d"]) == 1 else "Not Readmitted <30d (0)"
        st.markdown(
            f"""
            <div class="history-box">
            <b>Patient ID:</b> <code>{selected_row['patient_key']}</code> (patient_nbr: <code>{int(selected_row['patient_nbr'])}</code>)<br>
            <b>Demographics:</b> {selected_row['age']} · {selected_row['gender']} · {selected_row['race']}<br>
            <b>Primary / Secondary Dx:</b> {selected_row['diag_1_group']} (ICD-9: <code>{selected_row['diag_1']}</code>) / <code>{selected_row['diag_2']}</code><br>
            <b>Prior Utilization (1y):</b> {int(selected_row['number_inpatient'])} inpatient · {int(selected_row['number_emergency'])} ED · {int(selected_row['number_outpatient'])} outpatient<br>
            <b>Index Stay:</b> {int(selected_row['time_in_hospital'])} days · {int(selected_row['num_medications'])} meds · {int(selected_row['number_diagnoses'])} diagnoses · {int(selected_row['num_lab_procedures'])} labs<br>
            <b>Labs & Diabetes Regimen:</b> HbA1c <code>{selected_row['A1Cresult']}</code> · Glucose <code>{selected_row['max_glu_serum']}</code> · Insulin <code>{selected_row['insulin']}</code> · Med change <code>{selected_row['change']}</code><br>
            <b>Admission → Discharge:</b> {selected_row.get('admission_type_group', '—')} → {selected_row.get('discharge_group', '—')} (<i>{selected_row.get('discharge_disposition_desc', '—')}</i>)<br>
            <b>Historical Outcome:</b> {actual_txt}
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right_d:
        st.plotly_chart(
            local_shap_waterfall_chart(detail_res["shap_base_value"], detail_res["top_drivers"], detail_res["probability"]),
            width="stretch",
        )
        st.markdown("##### Rule-Based Recommended Discharge Actions")
        for rec in detail_res["recommendations"]:
            st.markdown(f"- ✅ {rec}")
        st.caption("Tip: Open the **What-If Tool** tab and click *Load Selected Patient* to test how clinical changes affect this score.")

# ===========================================================================
# TAB 4: MODEL INSIGHTS
# ===========================================================================
with tab_insights:
    st.subheader("Cross-Validated & Untouched Test Set Performance")
    comp_rows = []
    for name, cv_m in metrics["cv_results"].items():
        te_m = metrics["test_results"][name]
        comp_rows.append(
            {
                "Model": f"⭐ {name}" if name == best_model else name,
                "CV PR-AUC": cv_m["cv_pr_auc_mean"],
                "CV ROC-AUC": f"{cv_m['cv_roc_auc_mean']:.4f} ± {cv_m['cv_roc_auc_std']:.4f}",
                "Test ROC-AUC": te_m["roc_auc"],
                "Test PR-AUC": te_m["pr_auc"],
                "Test Brier": te_m["brier"],
                "Test ECE": te_m.get("ece"),
                "Recall@Top10%": te_m["recall_at_top_10pct"],
                "Recall@Top20%": te_m["recall_at_top_20pct"],
                "Lift@Top15%": te_m["lift_at_top_15pct"],
            }
        )
    st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)
    st.caption("Accuracy is omitted as a headline metric due to the 11.4% positive class imbalance.")

    tuning_info = metrics.get("tuning_summary")
    cal_comp = metrics.get("calibration_comparison")
    if tuning_info or cal_comp:
        tc_l, tc_r = st.columns(2)
        if tuning_info:
            with tc_l:
                st.markdown("##### PR-AUC Hyperparameter Tuning")
                st.markdown(
                    f"**Best CV PR-AUC:** `{tuning_info['best_cv_pr_auc']:.4f}` "
                    f"({tuning_info['n_iter']} candidates × 5 grouped folds, {tuning_info['elapsed_sec']}s)"
                )
                with st.expander("View tuned hyperparameters"):
                    st.json(tuning_info["best_params"])
        if cal_comp:
            with tc_r:
                st.markdown("##### Probability Calibration (OOF vs. Test)")
                cal_rows = [
                    {
                        "Method": f"⭐ {m}" if m == cal_method else m,
                        "OOF Brier": d["oof_brier"],
                        "OOF ECE": d["oof_ece"],
                        "Test Brier": d["test_brier"],
                        "Test ECE": d["test_ece"],
                    }
                    for m, d in cal_comp.items()
                ]
                st.dataframe(pd.DataFrame(cal_rows), width="stretch", hide_index=True)

    st.divider()
    st.subheader("Interactive Decision Threshold & Confusion Matrix")
    te_mode = st.radio(
        "Selection Mode",
        ["Manual Probability Cutoff", "Cost Ratio (Missed Readmission : Follow-Up Call)"],
        horizontal=True,
    )
    if te_mode.startswith("Cost Ratio"):
        cost_ratio = st.slider(
            "Cost Ratio (FN : FP)",
            min_value=2,
            max_value=30,
            value=10,
            step=1,
            help="How many times costlier a missed readmission is compared with an unnecessary follow-up call.",
        )
        t_val = round(1.0 / (cost_ratio + 1.0), 4)
        st.caption(f"Bayes-optimal threshold: `t* = 1 / ({cost_ratio} + 1) = {t_val:.4f}` (`{t_val*100:.2f}%`)")
    else:
        t_val = st.slider("Alert Threshold (probability)", 0.05, 0.45, float(high_t), step=0.01)

    tm = compute_classification_metrics(
        test_scored["readmit_30d"].to_numpy(),
        test_scored["pred_prob"].to_numpy(),
        threshold=t_val,
    )
    cm_col, stat_col = st.columns([1.05, 1.35])
    with cm_col:
        st.plotly_chart(
            interactive_confusion_matrix_chart(tm["tn"], tm["fp"], tm["fn"], tm["tp"], t_val),
            width="stretch",
        )
    with stat_col:
        sc1, sc2, sc3 = st.columns(3)
        sc1.metric("Patients Flagged", f"{tm['tp'] + tm['fp']:,}", f"{tm['positive_rate_pred']*100:.1f}% of discharges")
        sc2.metric("Precision (PPV)", f"{tm['precision']*100:.1f}%", f"{tm['tp']:,} true positives")
        sc3.metric("Recall (Sensitivity)", f"{tm['recall']*100:.1f}%", f"{tm['fn']:,} missed")
        sc4, sc5 = st.columns(2)
        sc4.metric("Specificity", f"{tm['specificity']*100:.1f}%")
        sc5.metric("F1 Score", f"{tm['f1']:.3f}")

        th_table = metrics.get("threshold_justification_table")
        if th_table:
            with st.expander("View Full Cost-Ratio & Recall-Target Justification Table"):
                st.dataframe(pd.DataFrame(th_table), width="stretch", hide_index=True)

    st.divider()
    st.subheader("Evaluation Curves & Global SHAP Explanations")
    col_a, col_b = st.columns(2)
    for target_col, fname, caption in [
        (col_a, "eval_roc_pr_curves.png", "ROC & Precision-Recall Curves (Untouched Test Set)"),
        (col_b, "eval_calibration_confusion.png", "Calibration Curve & Operational Confusion Matrix"),
        (col_a, "eval_gains_cost_curve.png", "Cumulative Gains / Lift & Illustrative Cost Curve"),
        (col_b, "shap_beeswarm.png", "Global SHAP Summary (Beeswarm)"),
    ]:
        fpath = FIGURES_DIR / fname
        if fpath.exists():
            target_col.image(str(fpath), caption=caption, width="stretch")

    if not shap_df.empty:
        st.plotly_chart(global_shap_bar_chart(shap_df, top_n=15), width="stretch")

    st.divider()
    st.subheader("Subgroup Fairness & Predicted-Risk Distribution Audit")
    fair_attr = st.selectbox("Inspect Demographic Attribute", ["race", "gender", "age"], key="ins_fair")
    sub_fair = fairness_df[fairness_df["attribute"] == fair_attr].drop(columns=["attribute"])
    st.dataframe(sub_fair, width="stretch", hide_index=True)
    st.plotly_chart(subgroup_risk_distribution_chart(test_scored, fair_attr, high_t), width="stretch")

    st.info(
        "**Key Fairness Findings:** Tight parity across **gender** (`AUC 0.690` F vs `0.674` M, cal. gap `≤0.0014`). "
        "Close parity between **AfricanAmerican** (`AUC 0.675`, flagged `15.9%`) and **Caucasian** (`AUC 0.681`, flagged `15.1%`); "
        "mild over-prediction in `Unknown` race (`+2.4 pp`). Largest disparity is by **age**: bimodal risk in `[20-30)` (`p90=37.2%`, `AUC=0.857`) "
        "vs. compressed scores in `[90-100)` (**`AUC=0.522`**, recall `19.1%`)."
    )
    fair_dist_fig = FIGURES_DIR / "fairness_risk_distributions.png"
    if fair_dist_fig.exists():
        st.image(str(fair_dist_fig), caption="2×3 Fairness Audit: Distributions & Error Rates (Gender, Race, Age)", width="stretch")

    with st.expander("📋 Data Cleaning Funnel, Model Card & Full Phase 4 Report"):
        st.dataframe(pd.DataFrame(cleaning_report["cleaning_steps"]), width="stretch", hide_index=True)
        if MODEL_CARD_PATH.exists():
            st.markdown(MODEL_CARD_PATH.read_text(encoding="utf-8"))
        if EXPLAIN_REPORT_PATH.exists():
            st.divider()
            st.markdown(EXPLAIN_REPORT_PATH.read_text(encoding="utf-8"))

# ===========================================================================
# TAB 5: WHAT-IF TOOL
# ===========================================================================
with tab_whatif:
    st.subheader("What-If Clinical Risk Simulator")
    st.caption(
        "Modify patient attributes (or click *Load Selected Patient* to start from the Patient Detail tab) "
        "to see how changes affect 30-day readmission risk, SHAP drivers, and care recommendations."
    )

    seed_pt = st.session_state.get("selected_patient_dict")
    base_prob = float(seed_pt["pred_prob"]) if seed_pt and "pred_prob" in seed_pt else None

    w_left, w_right = st.columns([1.25, 1.0])
    with w_left:
        edited_encounter = render_patient_form(seed_encounter=seed_pt, key_prefix="whatif")

    with w_right:
        res_w = predict_readmission_risk(edited_encounter, pipe=pipe, metrics=metrics, include_shap=True, top_n_drivers=8)
        w_tier = res_w["risk_tier"]
        w_badge = f"badge-{w_tier.lower()}"
        st.markdown(f'<span class="{w_badge}">SIMULATED: {w_tier.upper()} RISK</span>', unsafe_allow_html=True)

        if base_prob is not None:
            delta_pp = (res_w["probability"] - base_prob) * 100.0
            st.metric(
                "Simulated 30-Day Risk",
                f"{res_w['risk_pct']:.1f}%",
                f"{delta_pp:+.1f} pp vs. {seed_pt['patient_key']} ({base_prob*100:.1f}%)",
                delta_color="inverse",
            )

        st.plotly_chart(risk_gauge_chart(res_w["probability"], thresholds), width="stretch")
        st.plotly_chart(
            local_shap_waterfall_chart(res_w["shap_base_value"], res_w["top_drivers"], res_w["probability"]),
            width="stretch",
        )
        with st.expander("View Compact Driver Bar Chart"):
            st.plotly_chart(local_shap_bar_chart(res_w["top_drivers"]), width="stretch")

        st.markdown("##### Updated Rule-Based Actions")
        for rec in res_w["recommendations"]:
            st.markdown(f"- ✅ {rec}")
