"""
╔══════════════════════════════════════════════════════════╗
║   FRAUD DETECTION — STREAMLIT DASHBOARD                 ║
║   Run: streamlit run streamlit_app.py                   ║
╚══════════════════════════════════════════════════════════╝
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib, json, os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime

# ── Page config ────────────────────────────────────────────
st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;700&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* Dark background */
.stApp {
    background: #080c14;
    color: #e2e8f0;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #0d1117 !important;
    border-right: 1px solid #1e293b;
}

/* Metric cards */
div[data-testid="metric-container"] {
    background: linear-gradient(135deg, #0f1b2d 0%, #1a2540 100%);
    border: 1px solid #1e3a5f;
    border-radius: 12px;
    padding: 16px !important;
}
div[data-testid="metric-container"] label {
    color: #64748b !important;
    font-size: 0.75rem !important;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    font-family: 'Space Mono', monospace !important;
}
div[data-testid="metric-container"] [data-testid="metric-value"] {
    color: #38bdf8 !important;
    font-size: 1.8rem !important;
    font-weight: 700;
    font-family: 'Space Mono', monospace !important;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #0ea5e9, #6366f1);
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    font-family: 'Space Mono', monospace;
    letter-spacing: 0.05em;
    padding: 0.6rem 2rem;
    transition: all 0.2s;
}
.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 24px rgba(14,165,233,0.4);
}

/* Inputs */
.stSelectbox > div > div, .stNumberInput > div > div > input,
.stTextInput > div > div > input, .stDateInput > div > div > input {
    background: #0f1b2d !important;
    border: 1px solid #1e3a5f !important;
    border-radius: 8px !important;
    color: #e2e8f0 !important;
}

/* Section headers */
.section-header {
    font-family: 'Space Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: #0ea5e9;
    border-bottom: 1px solid #1e293b;
    padding-bottom: 8px;
    margin-bottom: 16px;
}

/* Fraud badge */
.fraud-badge {
    display: inline-block;
    padding: 10px 28px;
    border-radius: 50px;
    font-family: 'Space Mono', monospace;
    font-weight: 700;
    font-size: 1.1rem;
    letter-spacing: 0.1em;
}
.fraud-badge.fraud {
    background: rgba(239,68,68,0.15);
    border: 2px solid #ef4444;
    color: #ef4444;
}
.fraud-badge.legit {
    background: rgba(34,197,94,0.15);
    border: 2px solid #22c55e;
    color: #22c55e;
}

/* Cards */
.info-card {
    background: linear-gradient(135deg, #0f1b2d, #1a2540);
    border: 1px solid #1e3a5f;
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 12px;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background: #0d1117;
    border-bottom: 1px solid #1e293b;
    gap: 4px;
}
.stTabs [data-baseweb="tab"] {
    font-family: 'Space Mono', monospace;
    font-size: 0.75rem;
    letter-spacing: 0.08em;
    color: #64748b;
}
.stTabs [aria-selected="true"] {
    color: #38bdf8 !important;
    background: rgba(14,165,233,0.1) !important;
    border-radius: 6px;
}

/* Plotly chart backgrounds */
.js-plotly-plot { border-radius: 12px; overflow: hidden; }

/* Divider */
hr { border-color: #1e293b; }

/* File uploader */
.stFileUploader > div {
    background: #0f1b2d;
    border: 2px dashed #1e3a5f;
    border-radius: 12px;
}

/* Slider */
.stSlider > div > div > div > div {
    background: #0ea5e9 !important;
}
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════
#  LOAD MODEL
# ══════════════════════════════════════════════════════════
BASE_DIR = "fraud_outputs"

@st.cache_resource
def load_artefacts():
    model    = joblib.load(os.path.join(BASE_DIR, "fraud_model.pkl"))
    scaler   = joblib.load(os.path.join(BASE_DIR, "scaler.pkl"))
    features = joblib.load(os.path.join(BASE_DIR, "feature_names.pkl"))
    with open(os.path.join(BASE_DIR, "model_metadata.json")) as f:
        meta = json.load(f)
    return model, scaler, features, meta

model_loaded = os.path.exists(os.path.join(BASE_DIR, "fraud_model.pkl"))
if model_loaded:
    model, scaler, FEATURES, META = load_artefacts()
    OPTIMAL_THRESHOLD = META.get("optimal_threshold", 0.5)
else:
    st.error("⚠️ Model not found. Please run `fraud_detection_pipeline.py` first to train and save the model.")
    st.stop()

# ── Feature builder ────────────────────────────────────────
LOCATION_FIX = {"lon-don": "London, UK", "N.Y.C": "New York, NY"}

def build_features(tx: dict) -> pd.DataFrame:
    row = {}
    amount_raw = float(str(tx.get("Amount", 0)).replace("$","").replace(",",""))
    row["Amount"]              = amount_raw
    row["Age_of_Account_Days"] = float(tx.get("Age_of_Account_Days", 0))
    row["Customer_Risk_Score"] = float(tx.get("Customer_Risk_Score", 50))
    ts = pd.to_datetime(tx.get("Timestamp", datetime.now().isoformat()))
    row["hour"]              = ts.hour
    row["day_of_week"]       = ts.dayofweek
    row["month"]             = ts.month
    row["is_weekend"]        = int(ts.dayofweek >= 5)
    row["is_night"]          = int(ts.hour < 6 or ts.hour >= 22)
    row["log_amount"]        = np.log1p(amount_raw)
    row["risk_x_amount"]     = row["Customer_Risk_Score"] * amount_raw
    row["risk_x_log_amount"] = row["Customer_Risk_Score"] * row["log_amount"]
    row["account_age_bin"]   = min(4, int(row["Age_of_Account_Days"] / 365))
    row["is_high_risk"]      = int(row["Customer_Risk_Score"] >= 75)
    row["is_manual_entry"]   = int(tx.get("Entry_Mode","") == "Manual Entry")
    df = pd.DataFrame([row])
    loc = LOCATION_FIX.get(tx.get("Location",""), tx.get("Location",""))
    for col, val in [("Merchant_Name", tx.get("Merchant_Name","")),
                     ("Category",      tx.get("Category","")),
                     ("Card_Type",     tx.get("Card_Type","")),
                     ("Location",      loc),
                     ("Entry_Mode",    tx.get("Entry_Mode",""))]:
        dkey = f"{col}_{val}"
        if dkey in FEATURES:
            df[dkey] = 1
    for f in FEATURES:
        if f not in df.columns:
            df[f] = 0
    return df[FEATURES]

def predict_tx(tx: dict, threshold: float):
    X     = scaler.transform(build_features(tx))
    proba = model.predict_proba(X)[0, 1]
    label = int(proba >= threshold)
    risk  = "🔴 HIGH" if proba >= 0.7 else "🟡 MEDIUM" if proba >= 0.4 else "🟢 LOW"
    return proba, label, risk

# ══════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 20px 0 10px 0;'>
        <div style='font-size:2.5rem;'>🛡️</div>
        <div style='font-family: Space Mono, monospace; font-size:1rem;
                    font-weight:700; color:#38bdf8; letter-spacing:0.1em;'>
            FRAUD SHIELD
        </div>
        <div style='font-size:0.7rem; color:#64748b; letter-spacing:0.15em;
                    text-transform:uppercase; margin-top:4px;'>
            Detection System v1.0
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.divider()

    st.markdown('<div class="section-header">⚙ SETTINGS</div>', unsafe_allow_html=True)
    threshold = st.slider(
        "Detection Threshold",
        min_value=0.1, max_value=0.9,
        value=float(OPTIMAL_THRESHOLD), step=0.01,
        help="Lower = catch more fraud (more false positives). Higher = more precise."
    )
    st.caption(f"Optimal threshold from training: **{OPTIMAL_THRESHOLD:.2f}**")
    st.divider()

    st.markdown('<div class="section-header">📊 MODEL INFO</div>', unsafe_allow_html=True)
    m = META["test_metrics"]
    st.metric("ROC-AUC",   f"{m['ROC-AUC']:.4f}")
    st.metric("F1-Score",  f"{m['F1-Score']:.4f}")
    st.metric("Precision", f"{m['Precision']:.4f}")
    st.metric("Recall",    f"{m['Recall']:.4f}")
    st.divider()

    st.markdown('<div class="section-header">ℹ MODEL DETAILS</div>', unsafe_allow_html=True)
    st.caption(f"**Algorithm:** {META.get('model_class','XGBClassifier')}")
    st.caption(f"**Features:** {META.get('n_features', len(FEATURES))}")
    st.caption(f"**Training samples:** {META.get('train_samples','N/A'):,}" if isinstance(META.get('train_samples'), int) else f"**Training samples:** {META.get('train_samples','N/A')}")
    st.caption(f"**SMOTE:** {'✅ Applied' if META.get('smote_applied') else '❌ Not applied'}")

# ══════════════════════════════════════════════════════════
#  HEADER
# ══════════════════════════════════════════════════════════
st.markdown("""
<div style='padding: 32px 0 16px 0;'>
    <div style='font-family: Space Mono, monospace; font-size: 2rem;
                font-weight: 700; color: #f1f5f9; letter-spacing: -0.02em;'>
        Fraud Detection <span style='color:#0ea5e9;'>Dashboard</span>
    </div>
    <div style='color: #64748b; font-size: 0.95rem; margin-top: 6px;'>
        XGBoost · SMOTE · Real-time & Batch Prediction
    </div>
</div>
""", unsafe_allow_html=True)

# ── Top metrics row ─────────────────────────────────────────
m = META["test_metrics"]
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("🎯 ROC-AUC",   f"{m['ROC-AUC']:.4f}")
c2.metric("⚡ F1-Score",  f"{m['F1-Score']:.4f}")
c3.metric("🔍 Precision", f"{m['Precision']:.4f}")
c4.metric("📡 Recall",    f"{m['Recall']:.4f}")
c5.metric("✅ Accuracy",  f"{m['Accuracy']:.4f}")

st.markdown("<br>", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════
#  TABS
# ══════════════════════════════════════════════════════════
tab1, tab2, tab3 = st.tabs([
    "🔎  Single Prediction",
    "📁  Batch Prediction",
    "📊  Model Insights",
])


# ══════════════════════════════════════════════════════════
#  TAB 1 · SINGLE PREDICTION
# ══════════════════════════════════════════════════════════
with tab1:
    st.markdown("<br>", unsafe_allow_html=True)
    col_form, col_result = st.columns([1.1, 1], gap="large")

    with col_form:
        st.markdown('<div class="section-header">📋 TRANSACTION DETAILS</div>', unsafe_allow_html=True)

        r1c1, r1c2 = st.columns(2)
        with r1c1:
            merchant = st.selectbox("Merchant", [
                "Amazon","Apple Store","Best Buy","Netflix","Shell Gas",
                "Starbucks","Steam Games","Target","Uber","Walmart","Other"
            ])
            category = st.selectbox("Category", [
                "Electronics","Entertainment","Food & Dining","Grocery",
                "Online Shopping","Transport","Utilities"
            ])
            card_type = st.selectbox("Card Type", ["Visa","MasterCard","Amex"])
        with r1c2:
            location = st.selectbox("Location", [
                "New York, NY","London, UK","Paris, FR","Berlin, DE",
                "Tokyo, JP","Sydney, AU","Toronto, CA"
            ])
            entry_mode = st.selectbox("Entry Mode", ["Chip","Contactless","Manual Entry"])
            amount = st.number_input("Amount ($)", min_value=0.0,
                                     max_value=50000.0, value=250.0, step=10.0)

        r2c1, r2c2 = st.columns(2)
        with r2c1:
            risk_score = st.slider("Customer Risk Score", 0, 100, 50)
        with r2c2:
            acc_age = st.number_input("Account Age (days)", 0, 5000, 365)

        tx_date = st.date_input("Transaction Date", value=datetime.now().date())
        tx_time = st.time_input("Transaction Time", value=datetime.now().time())
        timestamp = datetime.combine(tx_date, tx_time).isoformat()

        predict_btn = st.button("🔍  Analyse Transaction", use_container_width=True)

    with col_result:
        st.markdown('<div class="section-header">⚡ PREDICTION RESULT</div>', unsafe_allow_html=True)

        if predict_btn:
            tx = {
                "Amount": amount, "Timestamp": timestamp,
                "Merchant_Name": merchant, "Category": category,
                "Card_Type": card_type, "Location": location,
                "Entry_Mode": entry_mode,
                "Age_of_Account_Days": acc_age,
                "Customer_Risk_Score": risk_score,
            }
            proba, label, risk = predict_tx(tx, threshold)

            # Gauge chart
            gauge_color = "#ef4444" if label == 1 else "#22c55e"
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=round(proba * 100, 1),
                title={"text": "Fraud Probability (%)",
                       "font": {"color": "#94a3b8", "size": 14,
                                "family": "Space Mono"}},
                number={"suffix": "%", "font": {"color": gauge_color,
                                                 "size": 42,
                                                 "family": "Space Mono"}},
                gauge={
                    "axis": {"range": [0, 100], "tickwidth": 1,
                             "tickcolor": "#334155",
                             "tickfont": {"color":"#64748b"}},
                    "bar": {"color": gauge_color, "thickness": 0.25},
                    "bgcolor": "#0f1b2d",
                    "borderwidth": 0,
                    "steps": [
                        {"range":[0,40],  "color":"rgba(34,197,94,0.12)"},
                        {"range":[40,70], "color":"rgba(234,179,8,0.12)"},
                        {"range":[70,100],"color":"rgba(239,68,68,0.12)"},
                    ],
                    "threshold": {
                        "line": {"color":"#fbbf24","width":3},
                        "thickness":0.8,
                        "value": threshold * 100
                    }
                }
            ))
            fig_gauge.update_layout(
                paper_bgcolor="#0f1b2d", plot_bgcolor="#0f1b2d",
                height=260, margin=dict(l=20,r=20,t=40,b=10)
            )
            st.plotly_chart(fig_gauge, use_container_width=True)

            badge_class = "fraud" if label == 1 else "legit"
            badge_text  = "⚠ FRAUD DETECTED" if label == 1 else "✓ LEGITIMATE"
            st.markdown(f"""
            <div style='text-align:center; margin: 8px 0 16px 0;'>
                <span class='fraud-badge {badge_class}'>{badge_text}</span>
            </div>
            """, unsafe_allow_html=True)

            # Details grid
            det1, det2 = st.columns(2)
            det1.metric("Risk Level", risk)
            det2.metric("Confidence", f"{max(proba, 1-proba)*100:.1f}%")

            # Feature breakdown
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown('<div class="section-header">🔬 KEY RISK SIGNALS</div>', unsafe_allow_html=True)

            signals = []
            if tx_time.hour < 6 or tx_time.hour >= 22:
                signals.append(("🌙 Night-time transaction", "high"))
            if entry_mode == "Manual Entry":
                signals.append(("⌨️ Manual entry mode", "high"))
            if risk_score >= 75:
                signals.append((f"⚠️ High risk score ({risk_score})", "high"))
            if amount > 2000:
                signals.append((f"💰 Large amount (${amount:,.2f})", "medium"))
            if tx_date.weekday() >= 5:
                signals.append(("📅 Weekend transaction", "low"))
            if acc_age < 90:
                signals.append((f"🆕 New account ({acc_age} days)", "medium"))

            if signals:
                for sig, level in signals:
                    color = {"high":"#ef4444","medium":"#f59e0b","low":"#22c55e"}[level]
                    st.markdown(
                        f'<div style="background:rgba(255,255,255,0.03);border-left:3px solid {color};'
                        f'padding:8px 12px;border-radius:4px;margin:4px 0;font-size:0.88rem;">'
                        f'{sig}</div>', unsafe_allow_html=True)
            else:
                st.success("No major risk signals detected.")
        else:
            st.markdown("""
            <div style='background:#0f1b2d;border:1px dashed #1e3a5f;border-radius:12px;
                        padding:48px;text-align:center;color:#334155;'>
                <div style='font-size:3rem;margin-bottom:12px;'>🔍</div>
                <div style='font-family: Space Mono, monospace; font-size:0.85rem;
                            letter-spacing:0.1em;'>
                    FILL IN TRANSACTION DETAILS<br>AND CLICK ANALYSE
                </div>
            </div>
            """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════
#  TAB 2 · BATCH PREDICTION
# ══════════════════════════════════════════════════════════
with tab2:
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-header">📁 UPLOAD CSV FOR BATCH SCORING</div>', unsafe_allow_html=True)

    st.info("Upload a CSV file with the same columns as the training data. "
            "Required: `Amount`, `Timestamp`, `Merchant_Name`, `Category`, "
            "`Card_Type`, `Location`, `Entry_Mode`, `Age_of_Account_Days`, `Customer_Risk_Score`")

    uploaded = st.file_uploader("Drop your CSV here", type=["csv"])

    if uploaded:
        raw = pd.read_csv(uploaded)
        st.markdown(f"**Loaded:** `{uploaded.name}` — {len(raw):,} transactions")
        st.dataframe(raw.head(5), use_container_width=True)

        if st.button("⚡  Run Batch Prediction", use_container_width=True):
            results = []
            prog = st.progress(0, text="Scoring transactions …")
            for i, row in raw.iterrows():
                tx = row.to_dict()
                try:
                    p, lbl, risk = predict_tx(tx, threshold)
                except Exception:
                    p, lbl, risk = 0.0, 0, "🟢 LOW"
                results.append({
                    **{k: row.get(k,"") for k in
                       ["Transaction_ID","Amount","Merchant_Name","Category","Location"]
                       if k in row},
                    "Fraud_Probability": round(p, 4),
                    "Prediction":        "FRAUD" if lbl else "LEGITIMATE",
                    "Risk_Level":        risk.replace("🔴 ","").replace("🟡 ","").replace("🟢 ",""),
                })
                prog.progress((i+1)/len(raw),
                              text=f"Scoring … {i+1}/{len(raw)}")
            prog.empty()

            results_df = pd.DataFrame(results)
            fraud_count = (results_df["Prediction"] == "FRAUD").sum()
            legit_count = len(results_df) - fraud_count

            # Summary metrics
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total Transactions", f"{len(results_df):,}")
            m2.metric("🚨 Fraud Detected",  f"{fraud_count:,}")
            m3.metric("✅ Legitimate",       f"{legit_count:,}")
            m4.metric("Fraud Rate",          f"{fraud_count/len(results_df)*100:.1f}%")

            # Donut chart
            fig_donut = go.Figure(go.Pie(
                labels=["Legitimate","Fraud"],
                values=[legit_count, fraud_count],
                hole=0.65,
                marker={"colors":["#22c55e","#ef4444"],
                        "line":{"color":"#080c14","width":3}},
                textinfo="label+percent",
                textfont={"color":"#e2e8f0","size":12},
            ))
            fig_donut.update_layout(
                paper_bgcolor="#0f1b2d", plot_bgcolor="#0f1b2d",
                font={"color":"#94a3b8"},
                legend={"font":{"color":"#94a3b8"}},
                height=300,
                annotations=[{"text":f"{fraud_count/len(results_df)*100:.1f}%<br>Fraud",
                               "font":{"size":18,"color":"#ef4444",
                                       "family":"Space Mono"},
                               "showarrow":False}]
            )

            # Probability histogram
            fig_hist = go.Figure()
            fig_hist.add_trace(go.Histogram(
                x=results_df["Fraud_Probability"],
                nbinsx=50, name="All transactions",
                marker_color="#0ea5e9", opacity=0.75
            ))
            fig_hist.add_vline(x=threshold, line_color="#fbbf24",
                               line_dash="dash",
                               annotation_text=f"Threshold {threshold:.2f}",
                               annotation_font_color="#fbbf24")
            fig_hist.update_layout(
                paper_bgcolor="#0f1b2d", plot_bgcolor="#0f1b2d",
                font={"color":"#94a3b8"},
                xaxis_title="Fraud Probability",
                yaxis_title="Count", height=300,
                xaxis={"gridcolor":"#1e293b"},
                yaxis={"gridcolor":"#1e293b"},
            )

            ch1, ch2 = st.columns(2)
            with ch1:
                st.markdown("**Prediction breakdown**")
                st.plotly_chart(fig_donut, use_container_width=True)
            with ch2:
                st.markdown("**Score distribution**")
                st.plotly_chart(fig_hist, use_container_width=True)

            # Results table
            st.markdown("**Scored Transactions**")
            st.dataframe(
                results_df.style.apply(
                    lambda r: ["background-color: rgba(239,68,68,0.12)"
                               if r["Prediction"]=="FRAUD"
                               else "" for _ in r], axis=1
                ),
                use_container_width=True
            )

            # Download
            csv_out = results_df.to_csv(index=False)
            st.download_button(
                "⬇️  Download Results CSV",
                data=csv_out,
                file_name=f"fraud_predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True
            )


# ══════════════════════════════════════════════════════════
#  TAB 3 · MODEL INSIGHTS
# ══════════════════════════════════════════════════════════
with tab3:
    st.markdown("<br>", unsafe_allow_html=True)

    ins1, ins2 = st.columns(2)

    with ins1:
        # Feature Importance
        st.markdown('<div class="section-header">🏆 TOP FEATURE IMPORTANCES</div>',
                    unsafe_allow_html=True)
        importances = pd.Series(
            model.feature_importances_, index=FEATURES
        ).nlargest(15).sort_values()

        fig_fi = go.Figure(go.Bar(
            x=importances.values,
            y=importances.index,
            orientation="h",
            marker={"color": importances.values,
                    "colorscale": "plasma",
                    "line": {"color":"#0f1b2d","width":0.5}},
        ))
        fig_fi.update_layout(
            paper_bgcolor="#0f1b2d", plot_bgcolor="#0f1b2d",
            font={"color":"#94a3b8","family":"DM Sans"},
            xaxis={"gridcolor":"#1e293b","title":"Importance"},
            yaxis={"gridcolor":"#1e293b"},
            height=460, margin=dict(l=10,r=10,t=10,b=10),
        )
        st.plotly_chart(fig_fi, use_container_width=True)

    with ins2:
        # Metrics radar
        st.markdown('<div class="section-header">📡 PERFORMANCE RADAR</div>',
                    unsafe_allow_html=True)
        m = META["test_metrics"]
        cats = ["Accuracy","Precision","Recall","F1-Score","ROC-AUC","Avg-Prec"]
        vals = [m.get(k,0) for k in cats]
        vals_plot = vals + [vals[0]]
        cats_plot  = cats + [cats[0]]

        fig_radar = go.Figure(go.Scatterpolar(
            r=vals_plot, theta=cats_plot, fill="toself",
            fillcolor="rgba(14,165,233,0.15)",
            line={"color":"#0ea5e9","width":2.5},
            marker={"color":"#0ea5e9","size":8},
        ))
        fig_radar.update_layout(
            polar={
                "bgcolor":"#0f1b2d",
                "radialaxis":{"visible":True,"range":[0,1],
                              "gridcolor":"#1e293b","linecolor":"#1e293b",
                              "tickfont":{"color":"#64748b","size":9}},
                "angularaxis":{"gridcolor":"#1e293b","linecolor":"#1e293b",
                               "tickfont":{"color":"#94a3b8","size":11}},
            },
            paper_bgcolor="#0f1b2d",
            font={"color":"#94a3b8"},
            height=460, margin=dict(l=50,r=50,t=30,b=30),
        )
        st.plotly_chart(fig_radar, use_container_width=True)

    # Hyperparameter summary
    st.markdown('<div class="section-header">🔧 BEST HYPERPARAMETERS</div>',
                unsafe_allow_html=True)
    params = META.get("best_params", {})
    p_cols = st.columns(min(len(params), 5))
    for i, (k, v) in enumerate(list(params.items())[:10]):
        p_cols[i % 5].metric(k, str(v))

    # Saved visualizations viewer
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-header">🖼 TRAINING VISUALIZATIONS</div>',
                unsafe_allow_html=True)

    plots = sorted([f for f in os.listdir(BASE_DIR) if f.endswith(".png")])
    if plots:
        plot_names = [p.replace(".png","").replace("_"," ").title() for p in plots]
        selected   = st.selectbox("Select visualization", plot_names)
        idx        = plot_names.index(selected)
        st.image(os.path.join(BASE_DIR, plots[idx]), use_container_width=True)
    else:
        st.info("Run the pipeline first to generate visualizations.")

# ── Footer ──────────────────────────────────────────────────
st.markdown("<br><br>", unsafe_allow_html=True)
st.divider()
st.markdown("""
<div style='text-align:center; color:#334155; font-family: Space Mono, monospace;
            font-size:0.7rem; letter-spacing:0.15em; padding:12px 0;'>
    FRAUD SHIELD · XGBoost · SMOTE · Built with Streamlit
</div>
""", unsafe_allow_html=True)
