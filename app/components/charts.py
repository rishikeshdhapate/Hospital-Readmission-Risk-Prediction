"""Plotly chart builders for the Hospital Readmission Risk Streamlit dashboard."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.evaluate import simulate_cost_impact

# Cohesive clinical palette
PRIMARY = "#1e3a5f"
TEAL = "#0d9488"
AMBER = "#d97706"
CRIMSON = "#dc2626"
SLATE = "#64748b"
TIER_COLORS = {"Low": TEAL, "Medium": AMBER, "High": CRIMSON}


def risk_gauge_chart(prob: float, thresholds: dict[str, float]) -> go.Figure:
    """Create a clean clinical risk gauge showing predicted 30-day probability."""
    pct = prob * 100.0
    med_pct = thresholds.get("medium_risk", 0.10) * 100.0
    high_pct = thresholds.get("high_risk", 0.17) * 100.0
    max_axis = max(50.0, np.ceil(max(pct, high_pct) / 10.0) * 10.0 + 10.0)

    bar_color = CRIMSON if pct >= high_pct else AMBER if pct >= med_pct else TEAL
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            number={"suffix": "%", "valueformat": ".1f", "font": {"size": 38, "color": bar_color}},
            title={"text": "30-Day Readmission Risk", "font": {"size": 15, "color": PRIMARY}},
            gauge={
                "axis": {"range": [0, max_axis], "ticksuffix": "%", "tickfont": {"size": 11}},
                "bar": {"color": bar_color, "thickness": 0.28},
                "bgcolor": "#f8fafc",
                "borderwidth": 1,
                "bordercolor": "#e2e8f0",
                "steps": [
                    {"range": [0, med_pct], "color": "#ccfbf1"},
                    {"range": [med_pct, high_pct], "color": "#fef3c7"},
                    {"range": [high_pct, max_axis], "color": "#fee2e2"},
                ],
                "threshold": {
                    "line": {"color": CRIMSON, "width": 3},
                    "thickness": 0.85,
                    "value": high_pct,
                },
            },
        )
    )
    fig.update_layout(height=255, margin=dict(l=20, r=20, t=42, b=10), paper_bgcolor="rgba(0,0,0,0)")
    return fig


def local_shap_bar_chart(drivers: list[dict]) -> go.Figure:
    """Horizontal diverging bar chart showing top local SHAP risk drivers."""
    df = pd.DataFrame(drivers).iloc[::-1]
    colors = [CRIMSON if v > 0 else TEAL for v in df["shap_value"]]
    fig = go.Figure(
        go.Bar(
            x=df["shap_value"],
            y=df["label"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.3f}" for v in df["shap_value"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Log-odds impact: %{x:+.4f}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_width=1, line_color=SLATE)
    fig.update_layout(
        title="Top Local Risk Drivers (SHAP Log-Odds Impact)",
        xaxis_title="← Decreases Risk   |   Increases Risk →",
        yaxis_title="",
        height=330,
        margin=dict(l=10, r=40, t=42, b=40),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_xaxes(gridcolor="#e2e8f0", zeroline=False)
    return fig


def risk_distribution_chart(df_scored: pd.DataFrame, high_t: float, med_t: float) -> go.Figure:
    """Histogram of predicted probabilities across the held-out cohort."""
    fig = go.Figure()
    probs_pct = df_scored["pred_prob"] * 100.0
    fig.add_trace(
        go.Histogram(
            x=probs_pct,
            nbinsx=45,
            marker_color=PRIMARY,
            opacity=0.82,
            name="Encounters",
            hovertemplate="Risk %{x:.1f}%<br>Count: %{y:,}<extra></extra>",
        )
    )
    fig.add_vline(
        x=med_t * 100.0,
        line_dash="dash",
        line_color=AMBER,
        annotation_text=f"Medium ({med_t*100:.1f}%)",
        annotation_position="top left",
    )
    fig.add_vline(
        x=high_t * 100.0,
        line_dash="dash",
        line_color=CRIMSON,
        annotation_text=f"High ({high_t*100:.1f}%)",
        annotation_position="top right",
    )
    fig.update_layout(
        title="Predicted 30-Day Risk Distribution (Held-Out Test Cohort)",
        xaxis_title="Predicted Probability (%)",
        yaxis_title="Number of Discharges",
        height=320,
        margin=dict(l=10, r=20, t=44, b=40),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
    )
    fig.update_yaxes(gridcolor="#e2e8f0")
    return fig


def tier_lift_chart(df_scored: pd.DataFrame, target_col: str = "readmit_30d") -> go.Figure:
    """Compare observed 30-day readmission rate across Low / Medium / High tiers."""
    order = ["Low", "Medium", "High"]
    stats = (
        df_scored.groupby("risk_tier")[target_col]
        .agg(count="count", rate="mean")
        .reindex(order)
        .reset_index()
    )
    overall_pct = df_scored[target_col].mean() * 100.0
    fig = go.Figure(
        go.Bar(
            x=stats["risk_tier"],
            y=stats["rate"] * 100.0,
            marker_color=[TIER_COLORS[t] for t in stats["risk_tier"]],
            text=[f"{r*100:.1f}%<br>(n={int(c):,})" for r, c in zip(stats["rate"], stats["count"])],
            textposition="outside",
            hovertemplate="<b>%{x} Risk</b><br>Observed rate: %{y:.2f}%<extra></extra>",
        )
    )
    fig.add_hline(
        y=overall_pct,
        line_dash="dot",
        line_color=SLATE,
        annotation_text=f"Cohort avg: {overall_pct:.1f}%",
        annotation_position="top left",
    )
    fig.update_layout(
        title="Observed 30-Day Readmission Rate by Risk Tier",
        yaxis_title="Observed Readmission Rate (%)",
        xaxis_title="",
        height=320,
        margin=dict(l=10, r=20, t=44, b=35),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        yaxis_range=[0, max(float(stats["rate"].max() * 100.0 * 1.3), 25.0)],
    )
    fig.update_yaxes(gridcolor="#e2e8f0")
    return fig


def cost_curve_chart(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    selected_pct: float,
    readmission_cost: float,
    intervention_cost: float,
    effectiveness: float,
) -> go.Figure:
    """Interactive net savings curve across outreach capacity percentages."""
    pcts = np.arange(5, 65, 5)
    model_nets, rand_nets = [], []
    for p in pcts:
        sim = simulate_cost_impact(
            y_true,
            y_prob,
            outreach_pct=float(p),
            readmission_cost=readmission_cost,
            intervention_cost=intervention_cost,
            effectiveness=effectiveness,
        )
        model_nets.append(sim["net_savings"])
        rand_nets.append(sim["random_baseline_net_savings"])

    sel_sim = simulate_cost_impact(
        y_true, y_prob, selected_pct, readmission_cost, intervention_cost, effectiveness
    )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=pcts,
            y=model_nets,
            mode="lines+markers",
            name="Model-guided outreach",
            line=dict(color=TEAL, width=3),
            hovertemplate="Target top %{x}%<br>Net savings: $%{y:,.0f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=pcts,
            y=rand_nets,
            mode="lines",
            name="Random outreach baseline",
            line=dict(color=SLATE, width=2, dash="dash"),
            hovertemplate="Target random %{x}%<br>Net savings: $%{y:,.0f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[selected_pct],
            y=[sel_sim["net_savings"]],
            mode="markers",
            name=f"Selected ({selected_pct:.0f}%)",
            marker=dict(color=CRIMSON, size=12, symbol="diamond"),
            hovertemplate=f"Selected {selected_pct:.0f}%<br>Net: ${sel_sim['net_savings']:,.0f}<extra></extra>",
        )
    )
    fig.add_hline(y=0, line_color="#94a3b8", line_width=1)
    fig.update_layout(
        title="Projected Net Savings vs. Outreach Capacity (Test Cohort)",
        xaxis_title="% of Discharges Receiving Transition-of-Care Bundle",
        yaxis_title="Net Savings ($)",
        height=340,
        margin=dict(l=15, r=20, t=44, b=40),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_yaxes(gridcolor="#e2e8f0", tickprefix="$", tickformat=",.0f")
    fig.update_xaxes(ticksuffix="%")
    return fig


def local_shap_waterfall_chart(base_value: float, drivers: list[dict], final_prob: float) -> go.Figure:
    """Interactive Plotly SHAP waterfall chart from expected log-odds to final prediction."""
    df = pd.DataFrame(drivers)
    final_logit = float(np.log(np.clip(final_prob, 1e-6, 1 - 1e-6) / (1.0 - np.clip(final_prob, 1e-6, 1 - 1e-6))))
    other_residual = final_logit - (base_value + float(df["shap_value"].sum()))

    labels = ["Baseline (avg)"] + df["label"].tolist()
    values = [base_value] + df["shap_value"].tolist()
    measures = ["absolute"] + ["relative"] * len(df)
    if abs(other_residual) > 0.005:
        labels.append("All other features")
        values.append(other_residual)
        measures.append("relative")
    labels.append(f"Final ({final_prob*100:.1f}%)")
    values.append(final_logit)
    measures.append("total")

    fig = go.Figure(
        go.Waterfall(
            orientation="h",
            measure=measures,
            y=labels[::-1],
            x=values[::-1],
            connector={"line": {"color": "#cbd5e1", "width": 1}},
            increasing={"marker": {"color": CRIMSON}},
            decreasing={"marker": {"color": TEAL}},
            totals={"marker": {"color": PRIMARY}},
            text=[f"{v:+.2f}" if m == "relative" else f"{v:.2f}" for v, m in zip(values[::-1], measures[::-1])],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Log-odds contribution: %{x:+.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        title="SHAP Waterfall — Individual Risk Drivers (Log-Odds)",
        xaxis_title="Model Log-Odds  (← Lower Risk  |  Higher Risk →)",
        yaxis_title="",
        height=390,
        margin=dict(l=10, r=45, t=42, b=38),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_xaxes(gridcolor="#e2e8f0", zeroline=True, zerolinecolor=SLATE)
    return fig


def subgroup_risk_distribution_chart(
    df_scored: pd.DataFrame,
    attr: str,
    high_threshold: float,
) -> go.Figure:
    """Box plot comparing predicted-risk distributions across demographic subgroups."""
    sub = df_scored[[attr, "pred_prob"]].dropna().copy()
    sub["pred_pct"] = sub["pred_prob"] * 100.0
    counts = sub[attr].value_counts()
    keep = counts[counts >= 100].index.tolist()
    sub = sub[sub[attr].isin(keep)]
    if attr == "age":
        order = [
            "[10-20)", "[20-30)", "[30-40)", "[40-50)", "[50-60)",
            "[60-70)", "[70-80)", "[80-90)", "[90-100)",
        ]
        keep = [g for g in order if g in keep]
    else:
        keep = sorted(keep)

    fig = go.Figure()
    for g in keep:
        vals = sub.loc[sub[attr] == g, "pred_pct"]
        fig.add_trace(
            go.Box(
                y=vals,
                name=f"{g}<br>(n={len(vals):,})",
                boxpoints=False,
                marker_color=PRIMARY,
                fillcolor="#bfdbfe",
                line=dict(color=PRIMARY, width=1.4),
                hovertemplate=f"<b>{g}</b><br>Predicted risk: %{{y:.1f}}%<extra></extra>",
            )
        )
    fig.add_hline(
        y=high_threshold * 100.0,
        line_dash="dash",
        line_color=CRIMSON,
        annotation_text=f"High-Risk cutoff ({high_threshold*100:.1f}%)",
        annotation_position="top right",
    )
    fig.update_layout(
        title=f"Predicted 30-Day Risk Distribution by {attr.title()}",
        yaxis_title="Predicted Probability (%)",
        height=350,
        margin=dict(l=15, r=20, t=44, b=45),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
    )
    fig.update_yaxes(gridcolor="#e2e8f0", range=[0, min(55.0, float(sub["pred_pct"].quantile(0.98) * 1.15))])
    return fig


def tier_distribution_donut_chart(df_scored: pd.DataFrame) -> go.Figure:
    """Donut chart showing Low / Medium / High risk tier volume and share."""
    order = ["Low", "Medium", "High"]
    counts = df_scored["risk_tier"].value_counts().reindex(order, fill_value=0)
    fig = go.Figure(
        go.Pie(
            labels=[f"{t} Risk" for t in order],
            values=counts.values,
            hole=0.52,
            marker=dict(colors=[TIER_COLORS[t] for t in order], line=dict(color="white", width=2)),
            textinfo="label+percent",
            hovertemplate="<b>%{label}</b><br>Patients: %{value:,} (%{percent})<extra></extra>",
        )
    )
    fig.update_layout(
        title="Risk-Tier Distribution (Low / Medium / High)",
        height=310,
        margin=dict(l=15, r=15, t=44, b=15),
        paper_bgcolor="rgba(0,0,0,0)",
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.08, xanchor="center", x=0.5),
    )
    return fig


def readmission_rate_by_group_chart(
    df_scored: pd.DataFrame,
    group_col: str,
    title: str,
    order: list[str] | None = None,
    horizontal: bool = False,
    target_col: str = "readmit_30d",
) -> go.Figure:
    """Bar chart of observed 30-day readmission rate by a clinical/demographic grouping."""
    stats = (
        df_scored.groupby(group_col)[target_col]
        .agg(count="count", rate="mean")
        .reset_index()
    )
    stats = stats[stats["count"] >= 20]
    if order is not None:
        stats = stats.set_index(group_col).reindex([g for g in order if g in set(stats[group_col])]).reset_index()
    else:
        stats = stats.sort_values("rate", ascending=horizontal)

    overall_pct = float(df_scored[target_col].mean() * 100.0)
    rates_pct = stats["rate"] * 100.0
    labels = stats[group_col].astype(str)

    if horizontal:
        fig = go.Figure(
            go.Bar(
                y=labels,
                x=rates_pct,
                orientation="h",
                marker_color=PRIMARY,
                text=[f"{r:.1f}% (n={int(c):,})" for r, c in zip(rates_pct, stats["count"])],
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>Readmission rate: %{x:.2f}%<extra></extra>",
            )
        )
        fig.add_vline(x=overall_pct, line_dash="dot", line_color=CRIMSON, annotation_text=f"Avg {overall_pct:.1f}%")
        fig.update_xaxes(title="30-Day Readmission Rate (%)", range=[0, float(rates_pct.max()) * 1.32], gridcolor="#e2e8f0")
    else:
        fig = go.Figure(
            go.Bar(
                x=labels,
                y=rates_pct,
                marker_color=TEAL,
                text=[f"{r:.1f}%" for r in rates_pct],
                textposition="outside",
                hovertemplate="<b>%{x}</b><br>Rate: %{y:.2f}%<br>Encounters: %{customdata:,}<extra></extra>",
                customdata=stats["count"],
            )
        )
        fig.add_hline(y=overall_pct, line_dash="dot", line_color=CRIMSON, annotation_text=f"Avg {overall_pct:.1f}%", annotation_position="top left")
        fig.update_yaxes(title="30-Day Readmission Rate (%)", range=[0, float(rates_pct.max()) * 1.25], gridcolor="#e2e8f0")

    fig.update_layout(
        title=title,
        height=315,
        margin=dict(l=15, r=30, t=44, b=40),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def interactive_confusion_matrix_chart(tn: int, fp: int, fn: int, tp: int, threshold: float) -> go.Figure:
    """Interactive Plotly confusion matrix heatmap updated live by the threshold slider."""
    z = [[tn, fp], [fn, tp]]
    text = [
        [f"<b>TN</b><br>{tn:,}", f"<b>FP</b><br>{fp:,}"],
        [f"<b>FN</b><br>{fn:,}", f"<b>TP</b><br>{tp:,}"],
    ]
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=["Pred: Not Readmitted", "Pred: Readmitted <30d"],
            y=["Actual: Not Readmitted", "Actual: Readmitted <30d"],
            colorscale=[[0, "#eff6ff"], [0.4, "#93c5fd"], [1, "#1e3a5f"]],
            text=text,
            texttemplate="%{text}",
            textfont={"size": 14},
            showscale=False,
            hovertemplate="%{y}<br>%{x}<br>Count: %{z:,}<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"Confusion Matrix @ Threshold = {threshold:.3f} ({threshold*100:.1f}%)",
        yaxis=dict(autorange="reversed"),
        height=310,
        margin=dict(l=15, r=15, t=46, b=35),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def global_shap_bar_chart(shap_df: pd.DataFrame, top_n: int = 15) -> go.Figure:
    """Interactive bar chart of global mean |SHAP| feature importances."""
    sub = shap_df.head(top_n).iloc[::-1]
    fig = go.Figure(
        go.Bar(
            x=sub["mean_abs_shap"],
            y=sub["label"],
            orientation="h",
            marker_color=PRIMARY,
            hovertemplate="<b>%{y}</b><br>Mean |SHAP|: %{x:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"Top {top_n} Global Risk Factors (Mean |SHAP|)",
        xaxis_title="Mean |SHAP value| (log-odds impact)",
        yaxis_title="",
        height=360,
        margin=dict(l=10, r=20, t=44, b=40),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_xaxes(gridcolor="#e2e8f0")
    return fig
