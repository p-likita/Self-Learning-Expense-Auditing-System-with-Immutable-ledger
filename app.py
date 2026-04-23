import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys, os

# Ensure all submodules are importable regardless of working directory
_APP_DIR = os.path.dirname(os.path.abspath(__file__))
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)
from data.generate_data import generate_full_dataset
from utils.features import FEATURE_COLS, engineer_features
from models.ml_pipeline import (run_full_pipeline, predict_transactions,
                                  self_learning_retrain, LOW_CONFIDENCE_THRESHOLD)
from ledger.immutable_ledger import add_to_ledger, verify_chain, get_ledger_df

# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AuditOS · ExpenseGuard",
    page_icon="⬡",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'About': "ExpenseGuard AI · Capstone Project · FY 2025-26"
    }
)

# ─── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;500;600;700;800&family=DM+Mono:wght@300;400;500&display=swap');

*, *::before, *::after { box-sizing: border-box; }

html, body, [class*="css"] {
    font-family: 'DM Mono', monospace;
    background: #080b0f;
}

.stApp {
    background: #080b0f;
    color: #c8c4b0;
}

/* ── SIDEBAR ─────────────────────────────────────────────────── */
section[data-testid="stSidebar"] {
    background: #0c1017 !important;
    border-right: 1px solid #1a2030;
    padding-top: 0 !important;
}
section[data-testid="stSidebar"] > div {
    padding-top: 0 !important;
}

/* Sidebar brand strip */
.sidebar-brand {
    background: #e8a020;
    padding: 18px 20px 14px;
    margin: 0 0 24px 0;
}
.sidebar-brand-name {
    font-family: 'Syne', sans-serif;
    font-size: 1.15rem;
    font-weight: 800;
    color: #080b0f;
    letter-spacing: -0.5px;
    line-height: 1;
}
.sidebar-brand-sub {
    font-size: 0.68rem;
    color: #3a2800;
    margin-top: 3px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}

/* Nav radio */
.stRadio > label {
    font-size: 0.75rem !important;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #5a6070 !important;
    margin-bottom: 6px;
}
.stRadio > div {
    gap: 2px !important;
}
.stRadio > div > label {
    font-size: 0.82rem !important;
    color: #8a8e9a !important;
    padding: 8px 12px !important;
    border-radius: 4px !important;
    border: none !important;
    background: transparent !important;
    font-family: 'DM Mono', monospace !important;
    transition: all 0.15s !important;
}
.stRadio > div > label:hover {
    color: #e8a020 !important;
    background: #141820 !important;
}
[data-testid="stMarkdownContainer"] p {
    font-family: 'DM Mono', monospace;
}

/* Sidebar metrics */
.sb-stat {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 7px 0;
    border-bottom: 1px solid #141820;
    font-size: 0.78rem;
}
.sb-stat-label { color: #5a6070; }
.sb-stat-val { color: #e8a020; font-weight: 500; }

/* ── BUTTONS ─────────────────────────────────────────────────── */
.stButton > button {
    background: transparent;
    color: #e8a020;
    border: 1px solid #e8a020;
    border-radius: 3px;
    font-family: 'DM Mono', monospace;
    font-size: 0.8rem;
    letter-spacing: 0.05em;
    padding: 9px 18px;
    transition: all 0.15s;
    width: 100%;
}
.stButton > button:hover {
    background: #e8a020;
    color: #080b0f;
}
.stButton > button:active {
    transform: scale(0.98);
}

/* ── HEADER ──────────────────────────────────────────────────── */
.page-header {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    padding: 28px 0 20px;
    border-bottom: 1px solid #1a2030;
    margin-bottom: 28px;
}
.page-header-left {}
.page-title {
    font-family: 'Syne', sans-serif;
    font-size: 2.2rem;
    font-weight: 800;
    color: #f0ead8;
    line-height: 1;
    letter-spacing: -1px;
}
.page-title span { color: #e8a020; }
.page-breadcrumb {
    font-size: 0.72rem;
    color: #3c4050;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin-bottom: 4px;
}
.page-badges {
    display: flex;
    gap: 8px;
    margin-top: 10px;
    flex-wrap: wrap;
}
.badge {
    font-size: 0.65rem;
    padding: 3px 9px;
    border: 1px solid #2a3040;
    border-radius: 2px;
    color: #5a6070;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}

/* ── KPI CARDS ───────────────────────────────────────────────── */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(6, 1fr);
    gap: 1px;
    background: #1a2030;
    border: 1px solid #1a2030;
    border-radius: 4px;
    overflow: hidden;
    margin-bottom: 32px;
}
.kpi-card {
    background: #0c1017;
    padding: 20px 18px;
    position: relative;
}
.kpi-card.alert { border-top: 2px solid #e84040; }
.kpi-card.warn  { border-top: 2px solid #e8a020; }
.kpi-card.ok    { border-top: 2px solid #20e860; }
.kpi-card.info  { border-top: 2px solid #4080e8; }
.kpi-label {
    font-size: 0.62rem;
    color: #3c4050;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    margin-bottom: 10px;
}
.kpi-value {
    font-family: 'Syne', sans-serif;
    font-size: 1.9rem;
    font-weight: 700;
    color: #f0ead8;
    line-height: 1;
}
.kpi-sub {
    font-size: 0.7rem;
    margin-top: 6px;
}
.kpi-sub.up   { color: #e84040; }
.kpi-sub.down { color: #20e860; }
.kpi-sub.muted{ color: #3c4050; }

/* ── SECTION HEADERS ─────────────────────────────────────────── */
.sec-header {
    display: flex;
    align-items: center;
    gap: 10px;
    margin: 28px 0 16px;
}
.sec-header-line {
    font-family: 'Syne', sans-serif;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: #e8a020;
}
.sec-header-rule {
    flex: 1;
    height: 1px;
    background: #1a2030;
}

/* ── DATA TABLE ──────────────────────────────────────────────── */
.stDataFrame {
    border: 1px solid #1a2030 !important;
    border-radius: 4px !important;
    font-size: 0.78rem !important;
}

/* ── TAGS ────────────────────────────────────────────────────── */
.tag {
    display: inline-block;
    padding: 2px 7px;
    border-radius: 2px;
    font-size: 0.7rem;
    font-weight: 500;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}
.tag-dup  { background: #2a0a0a; color: #e84040; border: 1px solid #3a1010; }
.tag-pol  { background: #2a1a00; color: #e8a020; border: 1px solid #3a2800; }
.tag-gho  { background: #0a0a2a; color: #6080e8; border: 1px solid #10103a; }
.tag-red  { background: #0a2a0a; color: #20e860; border: 1px solid #103a10; }
.tag-nor  { background: #1a2030; color: #5a6070; border: 1px solid #2a3040; }

/* ── LEDGER BLOCK ────────────────────────────────────────────── */
.lblock {
    background: #0c1017;
    border: 1px solid #1a2030;
    border-left: 3px solid #e8a020;
    padding: 12px 16px;
    margin: 4px 0;
    font-size: 0.76rem;
    border-radius: 0 4px 4px 0;
}
.lblock-hash { color: #e8a020; font-size: 0.7rem; word-break: break-all; }
.lblock-prev { color: #2a3040; font-size: 0.68rem; word-break: break-all; }
.lblock-id   { color: #f0ead8; }
.lblock-type { color: #e8a020; }

/* ── EXPANDER ────────────────────────────────────────────────── */
.stExpander {
    border: 1px solid #1a2030 !important;
    border-radius: 3px !important;
    background: #0c1017 !important;
}

/* ── MISC ────────────────────────────────────────────────────── */
.stSelectbox > div > div {
    background: #0c1017 !important;
    border-color: #1a2030 !important;
    color: #c8c4b0 !important;
    font-size: 0.82rem !important;
}
.stMultiSelect > div > div {
    background: #0c1017 !important;
    border-color: #1a2030 !important;
    font-size: 0.82rem !important;
}
.stSlider > div > div > div { background: #e8a020 !important; }
.stTextInput > div > div > input {
    background: #0c1017 !important;
    border-color: #1a2030 !important;
    color: #c8c4b0 !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 0.82rem !important;
}
.stNumberInput > div > div > input {
    background: #0c1017 !important;
    border-color: #1a2030 !important;
    color: #c8c4b0 !important;
    font-family: 'DM Mono', monospace !important;
}
.stForm {
    background: #0c1017 !important;
    border: 1px solid #1a2030 !important;
    border-radius: 4px !important;
    padding: 16px !important;
}
.stAlert {
    background: #0c1017 !important;
    border-color: #1a2030 !important;
    border-radius: 3px !important;
    color: #8a8e9a !important;
    font-size: 0.82rem !important;
}
div[data-testid="stInfo"] {
    background: #0c1017 !important;
    border-left: 3px solid #4080e8 !important;
    color: #8a8e9a !important;
    font-size: 0.82rem !important;
    border-radius: 0 3px 3px 0 !important;
}
div[data-testid="stWarning"] {
    background: #0c1017 !important;
    border-left: 3px solid #e8a020 !important;
    color: #8a8e9a !important;
    font-size: 0.82rem !important;
    border-radius: 0 3px 3px 0 !important;
}
div[data-testid="stSuccess"] {
    background: #0c1017 !important;
    border-left: 3px solid #20e860 !important;
    color: #8a8e9a !important;
    font-size: 0.82rem !important;
    border-radius: 0 3px 3px 0 !important;
}
.stSpinner > div { border-top-color: #e8a020 !important; }

.block-container { padding: 0 2rem 2rem !important; max-width: 100% !important; }

/* Hide streamlit default elements */
#MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ─── Plotly Theme ─────────────────────────────────────────────────────────────
BG_DARK  = "#080b0f"
BG_CARD  = "#0c1017"
BORDER   = "#1a2030"
AMBER    = "#e8a020"
RED      = "#e84040"
GREEN    = "#20e860"
BLUE     = "#4080e8"
TEXT_DIM = "#5a6070"
TEXT_MID = "#8a8e9a"
TEXT_LT  = "#c8c4b0"

PLOTLY_LAYOUT = dict(
    paper_bgcolor=BG_CARD,
    plot_bgcolor=BG_DARK,
    font=dict(family="DM Mono", color=TEXT_MID, size=11),
    xaxis=dict(gridcolor=BORDER, linecolor=BORDER, tickcolor=TEXT_DIM),
    yaxis=dict(gridcolor=BORDER, linecolor=BORDER, tickcolor=TEXT_DIM),
    legend=dict(bgcolor=BG_CARD, bordercolor=BORDER, font=dict(size=11)),
    margin=dict(l=16, r=16, t=36, b=16),
)

COLOR_SEQ = [AMBER, RED, GREEN, BLUE, "#a060e8", "#e86040"]
ANOMALY_COLORS = {
    "Normal": BLUE,
    "Duplicate": RED,
    "Policy Violation": AMBER,
    "Ghost Vendor": "#a060e8",
    "Redundant Spending": GREEN,
}

# ─── Helpers ──────────────────────────────────────────────────────────────────
def section(label):
    st.markdown(f"""
    <div class="sec-header">
        <span class="sec-header-line">{label}</span>
        <div class="sec-header-rule"></div>
    </div>""", unsafe_allow_html=True)

def kpi(value, label, sub="", kind="info"):
    return f"""<div class="kpi-card {kind}">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        {'<div class="kpi-sub muted">'+sub+'</div>' if sub else ''}
    </div>"""

def plotly_fig(fig, height=300, **extra):
    layout = {**PLOTLY_LAYOUT, "height": height, **extra}
    fig.update_layout(**layout)
    st.plotly_chart(fig, use_container_width=True)

# ─── Session State ────────────────────────────────────────────────────────────
for key, val in [
    ("df_raw", None), ("df_pred", None), ("metrics_before", None),
    ("metrics_after", None), ("best_model", None),
    ("pipeline_run", False), ("low_conf_reviewed", {})
]:
    if key not in st.session_state:
        st.session_state[key] = val

# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
        <div class="sidebar-brand-name">⬡ AuditOS</div>
        <div class="sidebar-brand-sub">ExpenseGuard AI · FY 2025-26</div>
    </div>""", unsafe_allow_html=True)

    page = st.radio("Navigate", [
        "Overview",
        "Anomaly Detection",
        "Self-Learning",
        "Model Performance",
        "Immutable Ledger",
        "Analytics",
    ], label_visibility="collapsed")

    st.markdown("<br>", unsafe_allow_html=True)

    if st.button("⚡ Generate & Train", use_container_width=True):
        run_pipeline()

    if st.session_state.pipeline_run:
        df_pred = st.session_state.df_pred
        chain   = verify_chain()
        n_flag  = int((df_pred["prediction"] == 1).sum())
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f"""
        <div class="sb-stat"><span class="sb-stat-label">Records</span><span class="sb-stat-val">{len(df_pred):,}</span></div>
        <div class="sb-stat"><span class="sb-stat-label">Flagged</span><span class="sb-stat-val">{n_flag:,}</span></div>
        <div class="sb-stat"><span class="sb-stat-label">Ledger</span><span class="sb-stat-val">{"Valid" if chain["valid"] else "Broken"} · {chain["length"]} blk</span></div>
        <div class="sb-stat"><span class="sb-stat-label">Best Model</span><span class="sb-stat-val">{str(st.session_state.best_model or "—")[:12]}</span></div>
        """, unsafe_allow_html=True)

    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown("""<div style="font-size:0.65rem;color:#2a3040;letter-spacing:0.08em;">
    RANDOM FOREST · GRADIENT BOOSTING<br>EXTRA TREES · ISOLATION FOREST<br>ONE-CLASS SVM · SHA-256 LEDGER
    </div>""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────────────
# PAGE HEADER
# ──────────────────────────────────────────────────────────────────────────────
PAGE_META = {
    "Overview":           ("OVERVIEW",          "Audit Dashboard"),
    "Anomaly Detection":  ("ANOMALY DETECTION", "Explore & Filter"),
    "Self-Learning":      ("SELF-LEARNING",      "Human-in-the-Loop"),
    "Model Performance":  ("MODEL PERFORMANCE", "Metrics & Comparison"),
    "Immutable Ledger":   ("IMMUTABLE LEDGER",  "SHA-256 Chain"),
    "Analytics":          ("ANALYTICS",          "Spend Intelligence"),
}
crumb, subtitle = PAGE_META.get(page, ("PAGE", ""))
st.markdown(f"""
<div class="page-header">
  <div class="page-header-left">
    <div class="page-breadcrumb">AuditOS · {crumb}</div>
    <div class="page-title">Expense<span>Guard</span></div>
    <div style="font-size:0.82rem;color:{TEXT_DIM};margin-top:6px;">{subtitle}</div>
  </div>
  <div style="text-align:right;padding-top:8px;">
    <div style="font-size:0.65rem;color:#2a3040;letter-spacing:0.1em;">CAPSTONE PROJECT</div>
    <div style="font-size:0.65rem;color:#2a3040;letter-spacing:0.1em;margin-top:2px;">FY 2025-26</div>
  </div>
</div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
def run_pipeline():
    import traceback
    try:
        with st.spinner("⚡ Generating dataset..."):
            df = generate_full_dataset()
            if df is None or not hasattr(df, "copy"):
                st.error(f"generate_full_dataset() returned {type(df)}")
                return
            st.session_state.df_raw = df
        with st.spinner("🧠 Training all models..."):
            results, metrics_before, best = run_full_pipeline(df, FEATURE_COLS)
            st.session_state.metrics_before = metrics_before
            st.session_state.best_model = best
        with st.spinner("🔍 Running predictions..."):
            df_pred = predict_transactions(df, FEATURE_COLS)
            st.session_state.df_pred = df_pred
            st.session_state.pipeline_run = True
            flagged = df_pred[(df_pred["prediction"] == 1) & (df_pred["confidence"] >= 0.80)]
            count = 0
            for _, row in flagged.iterrows():
                add_to_ledger(row.to_dict(), row.get("anomaly_type", "Anomaly"),
                              row["confidence"], row["model_used"])
                count += 1
        st.success(f"✅ Done! {count} anomalies secured in ledger.")
        st.rerun()
    except Exception as e:
        st.error(f"**Error:** {type(e).__name__}: {e}")
        st.code(traceback.format_exc())

if page == "Overview":
    if not st.session_state.pipeline_run:
        # ── Big launch screen ──────────────────────────────────────
        st.markdown(f"""
        <div style="
            background: linear-gradient(135deg, #0c1017 0%, #0f1520 100%);
            border: 1px solid #1a2030;
            border-left: 4px solid #e8a020;
            border-radius: 8px;
            padding: 36px 40px 32px;
            margin-bottom: 24px;
            text-align: center;
        ">
            <div style="font-size:0.65rem;color:#3c4050;letter-spacing:0.2em;text-transform:uppercase;margin-bottom:10px;">System Ready · Awaiting Initialization</div>
            <div style="font-family:'Syne',sans-serif;font-size:2.4rem;font-weight:800;color:#f0ead8;letter-spacing:-1px;line-height:1.1;">
                Expense<span style="color:#e8a020;">Guard</span> AI
            </div>
            <div style="font-size:0.85rem;color:#5a6070;margin-top:10px;margin-bottom:28px;">
                Self-Learning Expense Auditing System with Immutable Ledger
            </div>
            <div style="display:flex;justify-content:center;gap:10px;flex-wrap:wrap;margin-bottom:8px;">
                <span style="background:#1a2030;color:#8a8e9a;padding:4px 12px;border-radius:3px;font-size:0.65rem;letter-spacing:0.1em;">RANDOM FOREST</span>
                <span style="background:#1a2030;color:#8a8e9a;padding:4px 12px;border-radius:3px;font-size:0.65rem;letter-spacing:0.1em;">GRADIENT BOOSTING</span>
                <span style="background:#1a2030;color:#8a8e9a;padding:4px 12px;border-radius:3px;font-size:0.65rem;letter-spacing:0.1em;">ISOLATION FOREST</span>
                <span style="background:#1a2030;color:#8a8e9a;padding:4px 12px;border-radius:3px;font-size:0.65rem;letter-spacing:0.1em;">ONE-CLASS SVM</span>
                <span style="background:#1a2030;color:#8a8e9a;padding:4px 12px;border-radius:3px;font-size:0.65rem;letter-spacing:0.1em;">SHA-256 LEDGER</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # ── Big centred launch button ──────────────────────────────
        col_l, col_c, col_r = st.columns([1, 2, 1])
        with col_c:
            st.markdown("""
            <style>
            div[data-testid="stButton"] > button.launch-btn {
                font-size: 1rem !important;
                padding: 16px 0 !important;
                font-weight: 600 !important;
                letter-spacing: 0.1em !important;
            }
            </style>""", unsafe_allow_html=True)
            if st.button("⚡  GENERATE DATA & TRAIN MODELS", use_container_width=True, key="launch_main"):
                run_pipeline()

        st.markdown("<br>", unsafe_allow_html=True)

        # ── System components table ────────────────────────────────
        st.markdown(f"""
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:1px;background:#1a2030;border:1px solid #1a2030;border-radius:6px;overflow:hidden;">
            <div style="background:#0c1017;padding:14px 18px;">
                <div style="font-size:0.6rem;color:#3c4050;letter-spacing:0.14em;text-transform:uppercase;margin-bottom:6px;">Supervised Detection</div>
                <div style="font-size:0.82rem;color:#c8c4b0;">Random Forest · XGBoost · LightGBM</div>
            </div>
            <div style="background:#0c1017;padding:14px 18px;">
                <div style="font-size:0.6rem;color:#3c4050;letter-spacing:0.14em;text-transform:uppercase;margin-bottom:6px;">Unsupervised Detection</div>
                <div style="font-size:0.82rem;color:#c8c4b0;">Isolation Forest · One-Class SVM</div>
            </div>
            <div style="background:#0c1017;padding:14px 18px;border-top:1px solid #1a2030;">
                <div style="font-size:0.6rem;color:#3c4050;letter-spacing:0.14em;text-transform:uppercase;margin-bottom:6px;">Self-Learning</div>
                <div style="font-size:0.82rem;color:#c8c4b0;">Confidence-based retraining loop</div>
            </div>
            <div style="background:#0c1017;padding:14px 18px;border-top:1px solid #1a2030;">
                <div style="font-size:0.6rem;color:#3c4050;letter-spacing:0.14em;text-transform:uppercase;margin-bottom:6px;">Data Security</div>
                <div style="font-size:0.82rem;color:#c8c4b0;">AES Encryption + Blockchain chaining</div>
            </div>
            <div style="background:#0c1017;padding:14px 18px;border-top:1px solid #1a2030;">
                <div style="font-size:0.6rem;color:#3c4050;letter-spacing:0.14em;text-transform:uppercase;margin-bottom:6px;">Anomaly Types</div>
                <div style="font-size:0.82rem;color:#c8c4b0;">Duplicate · Ghost Vendor · Policy · Redundant</div>
            </div>
            <div style="background:#0c1017;padding:14px 18px;border-top:1px solid #1a2030;">
                <div style="font-size:0.6rem;color:#3c4050;letter-spacing:0.14em;text-transform:uppercase;margin-bottom:6px;">Dashboard</div>
                <div style="font-size:0.82rem;color:#c8c4b0;">Streamlit + Plotly · FY 2025-26</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        df_pred = st.session_state.df_pred
        total   = len(df_pred)
        flagged_n = int((df_pred["prediction"] == 1).sum())
        low_conf  = int((df_pred["confidence_level"] == "Low").sum())
        at_risk   = df_pred[df_pred["prediction"] == 1]["amount"].sum()
        chain     = verify_chain()

        st.markdown(f"""
        <div class="kpi-grid">
          {kpi(f"{total:,}",       "Total Transactions",  kind="info")}
          {kpi(f"{flagged_n:,}",   "Anomalies Detected",  sub=f"▲ {flagged_n/total*100:.1f}% of total", kind="alert")}
          {kpi(f"₹{at_risk/1e6:.1f}M", "At-Risk Amount",  sub=f"{at_risk/df_pred['amount'].sum()*100:.1f}% of spend", kind="alert")}
          {kpi(f"{low_conf:,}",    "Need Review",         sub="Low confidence", kind="warn")}
          {kpi(f"{chain['length']}","Ledger Blocks",      sub="Immutable", kind="ok")}
          {kpi("✓" if chain["valid"] else "✗", "Chain Integrity", sub="SHA-256", kind="ok" if chain["valid"] else "alert")}
        </div>""", unsafe_allow_html=True)

        col1, col2 = st.columns(2)

        with col1:
            section("Anomalies by Type")
            flagged_df = df_pred[df_pred["prediction"] == 1]
            if "anomaly_type" in flagged_df.columns:
                dist = flagged_df["anomaly_type"].value_counts().reset_index()
                dist.columns = ["type", "count"]
                fig = px.pie(dist, names="type", values="count",
                             color="type", color_discrete_map=ANOMALY_COLORS, hole=0.6)
                fig.update_traces(textfont=dict(family="DM Mono", size=10),
                                  marker=dict(line=dict(color=BG_DARK, width=2)))
                plotly_fig(fig, height=280, title="")

        with col2:
            section("At-Risk Spend by Department")
            dept_flag = flagged_df.groupby("department")["amount"].sum().reset_index()
            dept_flag = dept_flag.sort_values("amount", ascending=True)
            fig2 = px.bar(dept_flag, x="amount", y="department", orientation="h",
                          color_discrete_sequence=[RED])
            fig2.update_traces(marker_line_width=0, opacity=0.85)
            plotly_fig(fig2, height=280, title="")

        section("Monthly Anomaly Timeline")
        daily = df_pred[df_pred["prediction"] == 1].copy()
        daily["month"] = pd.to_datetime(daily["date"]).dt.to_period("M").astype(str)
        monthly = daily.groupby(["month", "anomaly_type"]).size().reset_index(name="count")
        fig3 = px.bar(monthly, x="month", y="count", color="anomaly_type",
                      color_discrete_map=ANOMALY_COLORS)
        fig3.update_traces(marker_line_width=0)
        plotly_fig(fig3, height=240, title="")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: ANOMALY DETECTION
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Anomaly Detection":
    if not st.session_state.pipeline_run:
        st.markdown(f"""<div style="background:#0c1017;border:1px solid #1a2030;border-left:4px solid #e8a020;border-radius:6px;padding:24px 28px;text-align:center;">
            <div style="font-size:1.1rem;color:#f0ead8;font-family:'Syne',sans-serif;font-weight:700;margin-bottom:8px;">No Data Yet</div>
            <div style="font-size:0.8rem;color:#5a6070;margin-bottom:20px;">Generate and train the model first to explore anomalies.</div>
        </div>""", unsafe_allow_html=True)
        col_l, col_c, col_r = st.columns([1,2,1])
        with col_c:
            if st.button("⚡ Generate & Train Now", use_container_width=True, key="btn_anomaly"):
                run_pipeline()
    else:
        df_pred = st.session_state.df_pred

        section("Filter & Explore")
        col1, col2, col3 = st.columns(3)
        with col1:
            atype = st.multiselect("Anomaly Type", df_pred["anomaly_type"].unique().tolist(),
                                   default=["Duplicate","Ghost Vendor","Policy Violation","Redundant Spending"])
        with col2:
            conf_lvl = st.multiselect("Confidence Level", ["High","Medium","Low"], default=["High","Medium"])
        with col3:
            dept_sel = st.multiselect("Department", sorted(df_pred["department"].unique()),
                                       default=sorted(df_pred["department"].unique()))

        mask = (
            (df_pred["anomaly_type"].isin(atype)) &
            (df_pred["confidence_level"].isin(conf_lvl)) &
            (df_pred["department"].isin(dept_sel)) &
            (df_pred["prediction"] == 1)
        )
        filtered = df_pred[mask]

        st.markdown(f"<div style='font-size:0.78rem;color:{TEXT_DIM};margin-bottom:10px;'>{len(filtered):,} transactions match filters</div>", unsafe_allow_html=True)

        display_cols = ["transaction_id","date","employee_id","department",
                        "vendor","category","amount","anomaly_type","confidence","confidence_level"]
        available = [c for c in display_cols if c in filtered.columns]
        show_df = filtered[available].copy()
        show_df["amount"] = show_df["amount"].apply(lambda x: f"₹{x:,.2f}")
        show_df["confidence"] = show_df["confidence"].apply(lambda x: f"{x:.1%}")
        st.dataframe(show_df.head(200), use_container_width=True, height=360)

        col_a, col_b = st.columns(2)
        with col_a:
            section("Amount vs Confidence")
            fig = px.scatter(filtered, x="confidence", y="amount", color="anomaly_type",
                             color_discrete_map=ANOMALY_COLORS,
                             hover_data=["employee_id","vendor","department"],
                             opacity=0.7, size_max=6)
            fig.add_vline(x=LOW_CONFIDENCE_THRESHOLD, line_dash="dot",
                          line_color=AMBER, annotation_text="Low conf. boundary",
                          annotation_font=dict(color=AMBER, size=10))
            plotly_fig(fig, height=300, title="")

        with col_b:
            section("Top Flagged Vendors")
            top_vendors = (filtered.groupby("vendor")
                           .agg(count=("transaction_id","count"), total=("amount","sum"))
                           .sort_values("count", ascending=False).head(10).reset_index())
            top_vendors["total"] = top_vendors["total"].apply(lambda x: f"₹{x:,.0f}")
            st.dataframe(top_vendors, use_container_width=True, height=300)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: SELF-LEARNING
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Self-Learning":
    if not st.session_state.pipeline_run:
        st.markdown(f"""<div style="background:#0c1017;border:1px solid #1a2030;border-left:4px solid #e8a020;border-radius:6px;padding:24px 28px;text-align:center;">
            <div style="font-size:1.1rem;color:#f0ead8;font-family:'Syne',sans-serif;font-weight:700;margin-bottom:8px;">No Data Yet</div>
            <div style="font-size:0.8rem;color:#5a6070;margin-bottom:20px;">Run the pipeline to generate low-confidence predictions for human review.</div>
        </div>""", unsafe_allow_html=True)
        col_l, col_c, col_r = st.columns([1,2,1])
        with col_c:
            if st.button("⚡ Generate & Train Now", use_container_width=True, key="btn_selflearn"):
                run_pipeline()
    else:
        df_pred = st.session_state.df_pred
        low_conf = df_pred[df_pred["confidence_level"] == "Low"].copy()

        section("Confidence Distribution")
        col1, col2 = st.columns([2,1])
        with col1:
            fig = px.histogram(df_pred, x="confidence", color="confidence_level",
                               color_discrete_map={"High": RED, "Medium": AMBER, "Low": GREEN},
                               nbins=40, opacity=0.85)
            fig.add_vline(x=LOW_CONFIDENCE_THRESHOLD, line_dash="dot",
                          line_color="#f0ead8",
                          annotation_text=f"Threshold ({LOW_CONFIDENCE_THRESHOLD})",
                          annotation_font=dict(color="#f0ead8", size=10))
            plotly_fig(fig, height=260, title="")
        with col2:
            breakdown = df_pred["confidence_level"].value_counts().reset_index()
            breakdown.columns = ["level","count"]
            fig2 = px.pie(breakdown, names="level", values="count", hole=0.6,
                          color="level",
                          color_discrete_map={"High": RED, "Medium": AMBER, "Low": GREEN})
            fig2.update_traces(marker=dict(line=dict(color=BG_DARK, width=2)))
            plotly_fig(fig2, height=260, title="")

        section(f"Review Low-Confidence Cases  ·  {len(low_conf):,} pending")
        st.markdown(f"<div style='font-size:0.78rem;color:{TEXT_DIM};margin-bottom:12px;'>Correct labels below. Confirmed samples join the retraining pool.</div>", unsafe_allow_html=True)

        review_sample = low_conf.sample(min(20, len(low_conf)), random_state=1)
        corrected_rows = []
        for idx, row in review_sample.iterrows():
            with st.expander(f"TXN {row['transaction_id']}  ·  {row.get('vendor','?')}  ·  ₹{row.get('amount',0):,.2f}  ·  {row.get('department','')}"):
                cols = st.columns([2,1,1])
                cols[0].markdown(f"<span style='font-size:0.8rem;color:{TEXT_DIM};'>Predicted:</span> <span style='color:{AMBER};font-size:0.8rem;'>{row.get('anomaly_type','?')}</span> &nbsp; <span style='color:{TEXT_DIM};font-size:0.8rem;'>Conf:</span> <span style='color:#f0ead8;font-size:0.8rem;'>{row['confidence']:.1%}</span>", unsafe_allow_html=True)
                label = cols[1].selectbox("Correct label", ["Anomaly (1)", "Normal (0)"],
                                          key=f"lbl_{idx}",
                                          index=0 if row.get("prediction", 1) == 1 else 1)
                if cols[2].button("✓ Confirm", key=f"conf_{idx}"):
                    corrected_rows.append({**row.to_dict(), "label": 1 if "Anomaly" in label else 0})
                    st.session_state.low_conf_reviewed[idx] = True

        reviewed_count = len(st.session_state.low_conf_reviewed)
        st.markdown(f"<div style='font-size:0.78rem;color:{GREEN};margin:10px 0;'>{reviewed_count} samples confirmed for retraining</div>", unsafe_allow_html=True)

        if st.button("⟳ Trigger Retraining") and reviewed_count > 0:
            reviewed_df = review_sample[review_sample.index.isin(st.session_state.low_conf_reviewed.keys())].copy()
            with st.spinner("Retraining models..."):
                results_after, best_after = self_learning_retrain(reviewed_df, FEATURE_COLS)
            if results_after:
                st.session_state.metrics_after = results_after
                st.success(f"Retrained. Best model: {best_after}")
                st.session_state.low_conf_reviewed = {}


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: MODEL PERFORMANCE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Model Performance":
    if not st.session_state.pipeline_run or not st.session_state.metrics_before:
        st.markdown(f"""<div style="background:#0c1017;border:1px solid #1a2030;border-left:4px solid #e8a020;border-radius:6px;padding:24px 28px;text-align:center;">
            <div style="font-size:1.1rem;color:#f0ead8;font-family:'Syne',sans-serif;font-weight:700;margin-bottom:8px;">No Model Data Yet</div>
            <div style="font-size:0.8rem;color:#5a6070;margin-bottom:20px;">Train the models first to view accuracy, F1, and radar comparisons.</div>
        </div>""", unsafe_allow_html=True)
        col_l, col_c, col_r = st.columns([1,2,1])
        with col_c:
            if st.button("⚡ Generate & Train Now", use_container_width=True, key="btn_model"):
                run_pipeline()
    else:
        metrics_before = st.session_state.metrics_before
        metrics_after  = st.session_state.metrics_after
        metric_names   = ["accuracy","precision","recall","f1","roc_auc"]

        section("Model Metrics — Initial Training")
        rows = []
        for model_name, m in metrics_before.items():
            row = {"Model": model_name}
            for mn in metric_names:
                v = m.get(mn, 0)
                row[mn.upper()] = f"{v:.4f}" if isinstance(v, float) else v
            rows.append(row)
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

        section("Radar Comparison")
        fig = go.Figure()
        for model_name, m in metrics_before.items():
            vals = [m.get(mn, 0) for mn in metric_names] + [m.get(metric_names[0], 0)]
            cats = [mn.upper() for mn in metric_names] + [metric_names[0].upper()]
            fig.add_trace(go.Scatterpolar(r=vals, theta=cats, name=model_name,
                                          fill="toself", opacity=0.55))
        fig.update_layout(
            polar=dict(bgcolor=BG_DARK,
                       radialaxis=dict(visible=True, range=[0,1], gridcolor=BORDER, tickcolor=TEXT_DIM),
                       angularaxis=dict(gridcolor=BORDER)),
            paper_bgcolor=BG_CARD, font=dict(family="DM Mono", color=TEXT_MID),
            legend=dict(bgcolor=BG_CARD, bordercolor=BORDER), height=360,
            margin=dict(l=40, r=40, t=40, b=40),
        )
        st.plotly_chart(fig, use_container_width=True)

        if metrics_after:
            section("Before vs After Retraining — F1 Score")
            models    = list(metrics_before.keys())
            f1_before = [metrics_before[m].get("f1", 0) for m in models]
            f1_after  = [metrics_after.get(m, {}).get("f1", 0) for m in models]
            fig2 = go.Figure()
            fig2.add_trace(go.Bar(name="Before", x=models, y=f1_before, marker_color=BLUE, opacity=0.8))
            fig2.add_trace(go.Bar(name="After Retraining", x=models, y=f1_after, marker_color=GREEN, opacity=0.8))
            fig2.update_layout(**PLOTLY_LAYOUT, barmode="group", height=300,
                               yaxis_range=[0,1], title="")
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("Complete Self-Learning retraining to see before/after comparison.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: IMMUTABLE LEDGER
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Immutable Ledger":
    chain_info = verify_chain()
    valid = chain_info["valid"]

    st.markdown(f"""
    <div class="kpi-grid" style="grid-template-columns:repeat(3,1fr);max-width:620px;">
      {kpi("VALID" if valid else "BROKEN", "Chain Integrity", sub="SHA-256", kind="ok" if valid else "alert")}
      {kpi(str(chain_info["length"]), "Total Blocks", kind="info")}
      {kpi("SHA-256", "Hash Algorithm", kind="info")}
    </div>""", unsafe_allow_html=True)

    ledger_df = get_ledger_df()
    if ledger_df.empty:
        st.info("No entries yet. Run the full pipeline to populate.")
    else:
        section("Ledger Entries")
        st.dataframe(ledger_df, use_container_width=True, height=320)

        section("Block Chain Visualization")
        show_n = min(8, len(ledger_df))
        for _, row in ledger_df.head(show_n).iterrows():
            st.markdown(f"""<div class="lblock">
                <span style="color:{TEXT_DIM};font-size:0.68rem;">Block #{int(row['index'])}</span>
                &nbsp;·&nbsp;
                <span class="lblock-id">{row['transaction_id']}</span>
                &nbsp;·&nbsp;
                <span class="lblock-type">{row['anomaly_type']}</span>
                &nbsp;·&nbsp;
                <span style="color:{TEXT_MID};">₹{float(row['amount']):,.2f}</span>
                <br>
                <span style="color:{TEXT_DIM};font-size:0.66rem;">HASH&nbsp;</span>
                <span class="lblock-hash">{row['hash']}</span>
                <br>
                <span style="color:{TEXT_DIM};font-size:0.66rem;">PREV&nbsp;</span>
                <span class="lblock-prev">{row['prev_hash']}</span>
            </div>""", unsafe_allow_html=True)

        section("Manual Ledger Entry")
        with st.form("manual_ledger"):
            c1, c2, c3 = st.columns(3)
            txn_id     = c1.text_input("Transaction ID", value="TXN_MANUAL_001")
            amount     = c2.number_input("Amount (₹)", value=5000.0)
            atype      = c3.selectbox("Anomaly Type", ["Duplicate","Ghost Vendor","Policy Violation","Redundant Spending"])
            dept       = c1.text_input("Department", value="Finance")
            emp        = c2.text_input("Employee ID", value="EMP0042")
            confidence = c3.slider("Confidence", 0.0, 1.0, 0.9)
            if st.form_submit_button("🔐 Add to Ledger"):
                block = add_to_ledger({
                    "transaction_id": txn_id, "amount": amount,
                    "department": dept, "employee_id": emp,
                    "vendor": "Manual Entry", "category": "Other", "date": "2024-01-01"
                }, atype, confidence, "Manual")
                st.success(f"Block #{block['index']} added. Hash: {block['hash'][:32]}...")
                st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: ANALYTICS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Analytics":
    if not st.session_state.pipeline_run:
        st.markdown(f"""<div style="background:#0c1017;border:1px solid #1a2030;border-left:4px solid #e8a020;border-radius:6px;padding:24px 28px;text-align:center;">
            <div style="font-size:1.1rem;color:#f0ead8;font-family:'Syne',sans-serif;font-weight:700;margin-bottom:8px;">No Data Yet</div>
            <div style="font-size:0.8rem;color:#5a6070;margin-bottom:20px;">Run the pipeline to unlock spend analytics and risk heatmaps.</div>
        </div>""", unsafe_allow_html=True)
        col_l, col_c, col_r = st.columns([1,2,1])
        with col_c:
            if st.button("⚡ Generate & Train Now", use_container_width=True, key="btn_analytics"):
                run_pipeline()
    else:
        df_pred = st.session_state.df_pred
        flagged = df_pred[df_pred["prediction"] == 1]

        total_flagged_amount = flagged["amount"].sum()
        total_amount         = df_pred["amount"].sum()

        st.markdown(f"""
        <div class="kpi-grid" style="grid-template-columns:repeat(3,1fr);max-width:620px;margin-bottom:28px;">
          {kpi(f"₹{total_flagged_amount/1e6:.2f}M", "Total At-Risk Amount", kind="alert")}
          {kpi(f"{total_flagged_amount/total_amount*100:.1f}%", "% of Total Spend", kind="warn")}
          {kpi(f"₹{flagged['amount'].mean():,.0f}", "Avg Flagged Amount", kind="info")}
        </div>""", unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        with col1:
            section("Total Spend by Category")
            cat_spend = df_pred.groupby("category")["amount"].sum().reset_index().sort_values("amount", ascending=False)
            fig = px.bar(cat_spend, x="category", y="amount", color_discrete_sequence=[AMBER])
            fig.update_traces(marker_line_width=0, opacity=0.85)
            plotly_fig(fig, height=280, title="")

        with col2:
            section("Total Spend by Department")
            dept_spend = df_pred.groupby("department")["amount"].sum().reset_index().sort_values("amount", ascending=True)
            fig2 = px.bar(dept_spend, x="amount", y="department", orientation="h",
                          color_discrete_sequence=["#a060e8"])
            fig2.update_traces(marker_line_width=0, opacity=0.85)
            plotly_fig(fig2, height=280, title="")

        section("Anomaly Heatmap — Department × Category")
        heat = flagged.groupby(["department","category"]).size().reset_index(name="count")
        heat_pivot = heat.pivot(index="department", columns="category", values="count").fillna(0)
        fig3 = px.imshow(heat_pivot, color_continuous_scale=[[0, BG_DARK],[0.5, "#3a1800"],[1, AMBER]],
                         text_auto=True, aspect="auto")
        fig3.update_traces(textfont=dict(family="DM Mono", size=10))
        fig3.update_layout(**PLOTLY_LAYOUT, height=320,
                           coloraxis_colorbar=dict(bgcolor=BG_CARD, tickcolor=TEXT_DIM))
        st.plotly_chart(fig3, use_container_width=True)

        section("Top High-Risk Employees")
        emp_risk = (flagged.groupby("employee_id")
                    .agg(flags=("transaction_id","count"), total=("amount","sum"), dept=("department","first"))
                    .sort_values("flags", ascending=False).head(15).reset_index())
        emp_risk["total"] = emp_risk["total"].apply(lambda x: f"₹{x:,.0f}")
        st.dataframe(emp_risk, use_container_width=True)
