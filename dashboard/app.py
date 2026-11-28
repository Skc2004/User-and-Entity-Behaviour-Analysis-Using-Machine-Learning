"""
Interactive Security Operations Center (SOC) Dashboard for User & Entity Behaviour Analytics.

Enables threat analysts to:
1. Inspect ranked alerts bounded by fixed operational investigation budgets (Top 1%, 2%).
2. Visualize the multi-modal balance across Time, Count, and Pattern anomalies via radar charts.
3. Contrast user activity against LDAP peer-group baselines.
4. Drill down into forensic root-cause attribution logs.
"""

from datetime import date, datetime
import numpy as np
import pandas as pd
import streamlit as st

from dashboard.components.log_drilldown import format_evidence_html
from dashboard.components.peer_comparison import create_peer_comparison_bar_chart
from dashboard.components.radar_chart import create_attribution_donut_chart, create_risk_radar_chart
from src.explainability.attribution import ExplainabilityAttributor
from src.ingestion.schemas import LogSource, UnifiedEvent

# Page configuration
st.set_page_config(
    page_title="UEBA Threat Hunter | SOC Console",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS styling
st.markdown("""
<style>
    .metric-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 16px;
        text-align: center;
    }
    .metric-val {
        font-size: 26px;
        font-weight: 700;
        color: #1e293b;
    }
    .metric-label {
        font-size: 13px;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_demonstration_alerts() -> pd.DataFrame:
    """
    Generates representative enterprise user-day alert records matching CERT r4.2 scenarios
    for real-time dashboard interaction.
    """
    np.random.seed(42)
    users = [f"USER_{i:04d}" for i in range(1, 251)]
    roles = ["Software Engineer", "IT Administrator", "Recruiter", "Accountant", "Sales"]
    departments = ["Engineering", "Infrastructure", "Human Resources", "Finance", "Commercial"]

    rows = []
    base_date = date(2010, 12, 1)

    for i, u in enumerate(users):
        r_idx = i % len(roles)
        # 98% nominal activity, 2% injected insider scenarios
        is_attack = (i in [7, 23, 42, 88, 115])

        if is_attack:
            risk = float(np.random.uniform(0.88, 0.99))
            c_time = float(np.random.uniform(0.80, 0.98))
            c_count = float(np.random.uniform(0.75, 0.95))
            c_pattern = float(np.random.uniform(0.60, 0.90))
            logons = int(np.random.randint(4, 9))
            after_hours = int(np.random.randint(2, 6))
            usb = int(np.random.randint(8, 25))
            files = int(np.random.randint(150, 450))
            ext_email = int(np.random.randint(40, 180))
            pri_driver = "TIME" if c_time >= max(c_count, c_pattern) else ("COUNT" if c_count >= c_pattern else "PATTERN")
        else:
            risk = float(np.random.beta(a=1.5, b=6.0) * 0.55)
            c_time = risk * float(np.random.uniform(0.7, 1.2))
            c_count = risk * float(np.random.uniform(0.7, 1.2))
            c_pattern = risk * float(np.random.uniform(0.7, 1.2))
            logons = int(np.random.randint(1, 3))
            after_hours = 0
            usb = 0
            files = int(np.random.randint(5, 30))
            ext_email = int(np.random.randint(0, 3))
            pri_driver = "COUNT" if c_count >= max(c_time, c_pattern) else ("TIME" if c_time >= c_pattern else "PATTERN")

        rows.append({
            "User ID": u,
            "Date": base_date.isoformat(),
            "Role": roles[r_idx],
            "Department": departments[r_idx],
            "Unified Risk": round(risk, 4),
            "Severity": ExplainabilityAttributor.classify_severity(risk),
            "Primary Driver": pri_driver,
            "c_time": round(min(1.0, c_time), 4),
            "c_count": round(min(1.0, c_count), 4),
            "c_pattern": round(min(1.0, c_pattern), 4),
            "logon_count": logons,
            "after_hours_activity_count": after_hours,
            "usb_connect_count": usb,
            "file_access_count": files,
            "email_external_count": ext_email,
            "is_ground_truth": is_attack
        })

    df = pd.DataFrame(rows)
    df.sort_values(by="Unified Risk", ascending=False, inplace=True)
    df.reset_index(drop=True, inplace=True)
    df["Rank"] = range(1, len(df) + 1)
    return df


def main():
    st.title("🛡️ User & Entity Behaviour Analytics (UEBA)")
    st.caption("SRM Institute of Science and Technology — Multi-Modal Explainable Threat Detection Platform")

    # Load data
    df_all = load_demonstration_alerts()

    # Sidebar: Investigation Controls
    st.sidebar.header("🔍 SOC Analyst Controls")
    budget_pct = st.sidebar.slider(
        "Investigation Budget (Top % of Fleet):",
        min_value=0.5,
        max_value=10.0,
        value=2.0,
        step=0.5,
        help="Simulates fixed analyst triage capacity (e.g. inspecting at most 2% of user-days daily)."
    )

    dept_filter = st.sidebar.multiselect(
        "Filter by Department:",
        options=sorted(df_all["Department"].unique()),
        default=[]
    )

    min_severity = st.sidebar.selectbox(
        "Minimum Severity:",
        options=["ALL", "CRITICAL", "HIGH", "MEDIUM", "LOW"],
        index=0
    )

    # Apply filters
    k_budget = max(1, int(np.ceil((budget_pct / 100.0) * len(df_all))))
    df_budgeted = df_all.iloc[:k_budget].copy()

    if dept_filter:
        df_budgeted = df_budgeted[df_budgeted["Department"].isin(dept_filter)]

    if min_severity != "ALL":
        severity_order = {"CRITICAL": 4, "HIGH": 3, "MEDIUM": 2, "LOW": 1}
        min_rank = severity_order.get(min_severity, 1)
        df_budgeted = df_budgeted[df_budgeted["Severity"].map(lambda s: severity_order.get(s, 1)) >= min_rank]

    # KPI Top Bar
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    with kpi1:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-val">{len(df_all):,}</div>
            <div class="metric-label">Evaluated User-Days</div>
        </div>""", unsafe_allow_html=True)
    with kpi2:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-val" style="color: #ef4444;">{len(df_budgeted)}</div>
            <div class="metric-label">Triage Priority Queue (Top {budget_pct}%)</div>
        </div>""", unsafe_allow_html=True)
    with kpi3:
        n_crit = int(np.sum(df_budgeted["Severity"] == "CRITICAL"))
        st.markdown(f"""<div class="metric-card">
            <div class="metric-val" style="color: #dc2626;">{n_crit}</div>
            <div class="metric-label">Critical Severity Threats</div>
        </div>""", unsafe_allow_html=True)
    with kpi4:
        top_driver = df_budgeted["Primary Driver"].mode()[0] if not df_budgeted.empty else "N/A"
        st.markdown(f"""<div class="metric-card">
            <div class="metric-val" style="color: #3b82f6;">{top_driver}</div>
            <div class="metric-label">Dominant Alert Driver</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")

    # Priority Queue Table
    st.subheader("📋 Triage Priority Queue (Ranked by Fused Risk)")
    display_cols = ["Rank", "User ID", "Role", "Department", "Unified Risk", "Severity", "Primary Driver"]
    st.dataframe(
        df_budgeted[display_cols].style.background_gradient(subset=["Unified Risk"], cmap="Reds"),
        use_container_width=True,
        height=220
    )

    if df_budgeted.empty:
        st.warning("No alerts match the active filter criteria.")
        return

    # Deep-dive Inspector
    st.markdown("---")
    st.subheader("🔬 Deep-Dive Forensic & Root-Cause Inspector")

    selected_user = st.selectbox(
        "Select User-Day from Priority Queue to Inspect:",
        options=df_budgeted["User ID"].tolist()
    )

    row = df_budgeted[df_budgeted["User ID"] == selected_user].iloc[0]

    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.markdown(f"#### Multi-Modal Risk Profile: `{selected_user}`")
        calibrated = {
            "time": float(row["c_time"]),
            "count": float(row["c_count"]),
            "pattern": float(row["c_pattern"])
        }
        fig_radar = create_risk_radar_chart(calibrated, peer_deviation_ratio=float(row["c_count"]), entity_novelty_iuf=float(row["c_pattern"]))
        st.plotly_chart(fig_radar, use_container_width=True)

        # Attribution percentage donut
        total_c = max(1e-6, sum(calibrated.values()))
        attr_weights = {k: v / total_c for k, v in calibrated.items()}
        fig_donut = create_attribution_donut_chart(attr_weights)
        st.plotly_chart(fig_donut, use_container_width=True)

    with col_right:
        st.markdown(f"#### Volumetric Comparison vs. `{row['Role']}` Baseline")
        user_counts = {
            "logon_count": row["logon_count"],
            "after_hours_activity_count": row["after_hours_activity_count"],
            "usb_connect_count": row["usb_connect_count"],
            "file_access_count": row["file_access_count"],
            "email_external_count": row["email_external_count"]
        }
        # Role peer baseline medians
        peer_medians = {
            "logon_count": 2,
            "after_hours_activity_count": 0,
            "usb_connect_count": 0,
            "file_access_count": 15,
            "email_external_count": 1
        }
        fig_bar = create_peer_comparison_bar_chart(user_counts, peer_medians)
        st.plotly_chart(fig_bar, use_container_width=True)

        st.markdown("#### 📑 Forensic Root-Cause Evidence")
        # Synthesize evidence package
        evidence = {
            "time_anomaly": {
                "timestamp": f"{row['Date']} 02:47:15",
                "activity": "Logon",
                "workstation": "PC-FINANCE-02",
                "is_after_hours": True
            } if row["after_hours_activity_count"] > 0 else None,
            "volumetric_spikes": [
                {"channel": "USB Connects", "contribution_share": 0.65},
                {"channel": "External Emails", "contribution_share": 0.35}
            ] if row["usb_connect_count"] > 0 else None,
            "sequential_anomaly": f"Unusual transition: 'Logon' -> 'USB_Connect' -> 'Bulk_Read' on foreign PC" if row["c_pattern"] > 0.6 else None
        }
        evidence_html = format_evidence_html(evidence)
        st.markdown(evidence_html, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
