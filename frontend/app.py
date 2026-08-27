"""
app.py
======
Streamlit frontend for the Loan Approval Prediction System.
A "Modern Banking Dashboard" themed UI that talks to the FastAPI backend.

Run locally:
    streamlit run app.py
"""

import os
from datetime import datetime

import streamlit as st

from utils import (
    API_URL,
    APIError,
    call_predict_api,
    check_backend_health,
    generate_pdf_report,
    get_model_info,
)

# --------------------------------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Loan Approval Prediction System",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

ASSETS_DIR = os.path.join(os.path.dirname(__file__), "assets")
LOGO_PATH = os.path.join(ASSETS_DIR, "logo.png")

PRIMARY = "#2563EB"
SECONDARY = "#0F172A"
BACKGROUND = "#F8FAFC"
SUCCESS = "#16A34A"
DANGER = "#DC2626"

# --------------------------------------------------------------------------
# CUSTOM CSS — "Modern Banking Dashboard"
# --------------------------------------------------------------------------
st.markdown(f"""
<style>
    .stApp {{
        background-color: {BACKGROUND};
    }}
    #MainMenu, footer {{visibility: hidden;}}

    .hero {{
        background: linear-gradient(120deg, {SECONDARY} 0%, #1E3A8A 100%);
        border-radius: 20px;
        padding: 40px 44px;
        color: white;
        margin-bottom: 28px;
        box-shadow: 0 10px 30px rgba(15, 23, 42, 0.25);
    }}
    .hero h1 {{
        font-size: 2.3rem;
        font-weight: 800;
        margin-bottom: 4px;
    }}
    .hero p {{
        font-size: 1.05rem;
        opacity: 0.9;
        margin-bottom: 0;
    }}
    .badge {{
        display: inline-block;
        background: rgba(255,255,255,0.14);
        border: 1px solid rgba(255,255,255,0.25);
        border-radius: 999px;
        padding: 4px 14px;
        font-size: 0.8rem;
        margin-top: 14px;
        margin-right: 8px;
    }}

    .metric-card {{
        background: white;
        border-radius: 16px;
        padding: 20px 22px;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.06);
        border: 1px solid #E2E8F0;
        height: 100%;
    }}
    .metric-card h3 {{
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748B;
        margin-bottom: 6px;
        font-weight: 600;
    }}
    .metric-card p {{
        font-size: 1.7rem;
        font-weight: 800;
        color: {SECONDARY};
        margin: 0;
    }}

    .section-title {{
        font-size: 1.3rem;
        font-weight: 700;
        color: {SECONDARY};
        margin: 8px 0 16px 0;
        display: flex;
        align-items: center;
        gap: 8px;
    }}

    .form-card {{
        background: white;
        border-radius: 18px;
        padding: 28px 30px;
        box-shadow: 0 4px 18px rgba(15, 23, 42, 0.06);
        border: 1px solid #E2E8F0;
        margin-bottom: 20px;
    }}

    .result-approved {{
        background: linear-gradient(135deg, #16A34A 0%, #15803D 100%);
        border-radius: 18px;
        padding: 28px 32px;
        color: white;
        box-shadow: 0 10px 26px rgba(22, 163, 74, 0.25);
        animation: fadeIn 0.6s ease-in-out;
    }}
    .result-rejected {{
        background: linear-gradient(135deg, #DC2626 0%, #B91C1C 100%);
        border-radius: 18px;
        padding: 28px 32px;
        color: white;
        box-shadow: 0 10px 26px rgba(220, 38, 38, 0.25);
        animation: fadeIn 0.6s ease-in-out;
    }}
    .result-approved h2, .result-rejected h2 {{
        font-size: 1.8rem;
        margin-bottom: 6px;
    }}
    .result-approved p, .result-rejected p {{
        opacity: 0.95;
        margin: 2px 0;
    }}
    @keyframes fadeIn {{
        from {{opacity: 0; transform: translateY(8px);}}
        to {{opacity: 1; transform: translateY(0);}}
    }}

    .stButton>button {{
        background: {PRIMARY};
        color: white;
        border-radius: 10px;
        padding: 10px 26px;
        font-weight: 600;
        border: none;
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.3);
    }}
    .stButton>button:hover {{
        background: #1D4ED8;
        color: white;
    }}

    .sidebar-section {{
        background: white;
        border-radius: 12px;
        padding: 14px 16px;
        margin-bottom: 14px;
        border: 1px solid #E2E8F0;
    }}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------------------------------
# SESSION STATE
# --------------------------------------------------------------------------
if "history" not in st.session_state:
    st.session_state.history = []
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "last_applicant" not in st.session_state:
    st.session_state.last_applicant = None


# --------------------------------------------------------------------------
# SIDEBAR
# --------------------------------------------------------------------------
with st.sidebar:
    if os.path.exists(LOGO_PATH):
        st.image(LOGO_PATH, width=70)
    st.markdown("## Loan Approval AI")
    st.caption("Fintech-grade eligibility assessment")

    st.markdown("---")
    st.markdown("#### 📋 Project Overview")
    st.markdown(
        "An end-to-end ML system that predicts loan approval likelihood "
        "from applicant financial and demographic data, served via a "
        "FastAPI backend and this Streamlit dashboard."
    )

    st.markdown("#### 🔄 Workflow")
    st.markdown(
        "1. Data cleaning & EDA\n"
        "2. Preprocessing pipeline (impute, scale, encode)\n"
        "3. Model comparison (9 algorithms)\n"
        "4. Best model selection by ROC-AUC\n"
        "5. FastAPI serving + Streamlit UI"
    )

    st.markdown("#### 🛠️ Tech Stack")
    st.markdown("`Python` `scikit-learn` `FastAPI` `Streamlit` `Pandas` `Joblib`")

    st.markdown("#### 🤖 Model Used")
    info = get_model_info()
    model_name = info.get("model_name", "AdaBoostClassifier")
    st.markdown(f"**{model_name}** (best of 9 models compared by ROC-AUC)")

    st.markdown("---")
    st.markdown("#### 👨‍💻 Developer")
    st.markdown("Built as a production-ready ML showcase project.")
    st.markdown("[🔗 GitHub Repository](https://github.com)")
    st.markdown("[💼 LinkedIn Profile](https://linkedin.com)")

    st.markdown("---")
    health = check_backend_health()
    if health["ok"]:
        st.success("🟢 Backend Online")
    else:
        st.error(f"🔴 Backend Offline\n\n{health['detail']}")
    st.caption(f"API: `{API_URL}`")


# --------------------------------------------------------------------------
# HERO / HOME SECTION
# --------------------------------------------------------------------------
st.markdown(f"""
<div class="hero">
    <h1>🏦 Loan Approval Prediction System</h1>
    <p>AI Powered Loan Eligibility Assessment</p>
    <span class="badge">⚡ Real-time Inference</span>
    <span class="badge">🔒 Secure & Validated</span>
    <span class="badge">📊 Explainable Predictions</span>
</div>
""", unsafe_allow_html=True)

col1, col2, col3, col4 = st.columns(4)
model_accuracy = info.get("test_accuracy")
model_auc = info.get("test_roc_auc")
with col1:
    st.markdown(f"""<div class="metric-card"><h3>Model Accuracy</h3>
    <p>{f"{model_accuracy*100:.1f}%" if model_accuracy else "N/A"}</p></div>""", unsafe_allow_html=True)
with col2:
    st.markdown(f"""<div class="metric-card"><h3>ROC-AUC Score</h3>
    <p>{f"{model_auc:.2f}" if model_auc else "N/A"}</p></div>""", unsafe_allow_html=True)
with col3:
    st.markdown(f"""<div class="metric-card"><h3>Algorithm</h3>
    <p style="font-size:1.15rem;">{model_name}</p></div>""", unsafe_allow_html=True)
with col4:
    st.markdown(f"""<div class="metric-card"><h3>Predictions Today</h3>
    <p>{len(st.session_state.history)}</p></div>""", unsafe_allow_html=True)

st.write("")


# --------------------------------------------------------------------------
# INPUT FORM
# --------------------------------------------------------------------------
st.markdown('<div class="section-title">📝 Applicant Details</div>', unsafe_allow_html=True)

with st.form("loan_form"):
    st.markdown('<div class="form-card">', unsafe_allow_html=True)

    st.markdown("**Personal Information**")
    c1, c2, c3 = st.columns(3)
    gender = c1.selectbox("Gender", ["Male", "Female"])
    marital_status = c2.selectbox("Marital Status", ["Married", "Single"])
    education_level = c3.selectbox("Education Level", ["Graduate", "Not Graduate"])

    st.markdown("**Employment & Property**")
    c4, c5, c6 = st.columns(3)
    employment_status = c4.selectbox("Employment Status", ["Full-Time", "Part-Time", "Self-Employed", "Unemployed"])
    employer_category = c5.selectbox("Employer Category", ["Private", "Government", "MNC", "Startup"])
    property_area = c6.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])

    st.markdown("**Financial Details**")
    c7, c8, c9 = st.columns(3)
    applicant_income = c7.number_input("Applicant Monthly Income ($)", min_value=0.0, max_value=1_000_000.0,
                                        value=6000.0, step=100.0)
    coapplicant_income = c8.number_input("Co-applicant Monthly Income ($)", min_value=0.0, max_value=1_000_000.0,
                                          value=2000.0, step=100.0)
    savings = c9.number_input("Total Savings ($)", min_value=0.0, max_value=10_000_000.0, value=20000.0, step=500.0)

    c10, c11, c12 = st.columns(3)
    credit_score = c10.slider("Credit Score", min_value=300, max_value=900, value=750)
    dti_ratio = c11.slider("Debt-to-Income Ratio", min_value=0.0, max_value=1.0, value=0.25, step=0.01)
    loan_purpose = c12.selectbox("Loan Purpose", ["Home", "Education", "Business", "Personal", "Car"])

    st.markdown('</div>', unsafe_allow_html=True)

    fc1, fc2 = st.columns([1, 1])
    submitted = fc1.form_submit_button("🔮 Predict Loan Approval", use_container_width=True)
    reset = fc2.form_submit_button("♻️ Reset Form", use_container_width=True)

if reset:
    st.session_state.last_result = None
    st.session_state.last_applicant = None
    st.rerun()

if submitted:
    applicant = {
        "gender": gender,
        "marital_status": marital_status,
        "education_level": education_level,
        "applicant_income": applicant_income,
        "coapplicant_income": coapplicant_income,
        "credit_score": credit_score,
        "dti_ratio": dti_ratio,
        "savings": savings,
        "property_area": property_area,
        "employment_status": employment_status,
        "loan_purpose": loan_purpose,
        "employer_category": employer_category,
    }

    with st.spinner("Analyzing applicant profile..."):
        try:
            result = call_predict_api(applicant)
            st.session_state.last_result = result
            st.session_state.last_applicant = applicant
            st.session_state.history.append({
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                **applicant,
                **result,
            })
        except APIError as e:
            st.error(str(e))
            st.session_state.last_result = None


# --------------------------------------------------------------------------
# PREDICTION RESULT
# --------------------------------------------------------------------------
if st.session_state.last_result:
    result = st.session_state.last_result
    applicant = st.session_state.last_applicant
    approved = result["prediction"] == "Approved"
    prob_pct = result["probability"] * 100

    st.markdown('<div class="section-title">📊 Prediction Result</div>', unsafe_allow_html=True)

    css_class = "result-approved" if approved else "result-rejected"
    icon = "✅" if approved else "❌"
    label = "Loan Approved" if approved else "Loan Rejected"

    rc1, rc2 = st.columns([2, 1])
    with rc1:
        st.markdown(f"""
        <div class="{css_class}">
            <h2>{icon} {label}</h2>
            <p>Approval Probability: <strong>{prob_pct:.2f}%</strong></p>
            <p>Risk Level: <strong>{result['risk_level']}</strong></p>
        </div>
        """, unsafe_allow_html=True)

    with rc2:
        st.metric("Confidence", f"{prob_pct:.1f}%", delta=f"{'Above' if prob_pct>=50 else 'Below'} threshold")
        st.progress(min(max(prob_pct / 100, 0.0), 1.0))

    # Probability gauge
    try:
        import plotly.graph_objects as go
        gauge_color = SUCCESS if approved else DANGER
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prob_pct,
            number={"suffix": "%"},
            title={"text": "Approval Probability"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": gauge_color},
                "steps": [
                    {"range": [0, 45], "color": "#FEE2E2"},
                    {"range": [45, 75], "color": "#FEF3C7"},
                    {"range": [75, 100], "color": "#DCFCE7"},
                ],
                "threshold": {"line": {"color": SECONDARY, "width": 3}, "value": 50},
            },
        ))
        fig.update_layout(height=280, margin=dict(l=20, r=20, t=50, b=10))
        st.plotly_chart(fig, use_container_width=True)
    except ImportError:
        st.info("Install `plotly` to see the probability gauge chart.")

    # Applicant summary / explanation
    st.markdown('<div class="section-title">🔍 Why this prediction?</div>', unsafe_allow_html=True)
    ec1, ec2 = st.columns(2)
    with ec1:
        st.markdown("**Applicant Summary**")
        st.table({
            "Field": [k.replace("_", " ").title() for k in applicant.keys()],
            "Value": list(applicant.values()),
        })
    with ec2:
        st.markdown("**Key Drivers (from model training)**")
        st.markdown(
            "- **Credit Score** is the strongest predictor of approval\n"
            "- **DTI Ratio** — lower debt-to-income improves approval odds\n"
            "- **Applicant & Co-applicant Income** — higher combined income helps\n"
            "- **Savings** — a stronger safety net improves approval odds\n"
        )
        st.caption(f"Prediction generated at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Download PDF report
    st.markdown("")
    try:
        pdf_bytes = generate_pdf_report(applicant, result)
        st.download_button(
            "📄 Download Prediction Report (PDF)",
            data=pdf_bytes,
            file_name=f"loan_prediction_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
            mime="application/pdf",
        )
    except Exception as e:
        st.warning(f"Could not generate PDF report: {e}")


# --------------------------------------------------------------------------
# PREDICTION HISTORY (this session)
# --------------------------------------------------------------------------
if st.session_state.history:
    st.markdown('<div class="section-title">🕒 Prediction History (this session)</div>', unsafe_allow_html=True)
    hist_display = [
        {
            "Time": h["timestamp"],
            "Prediction": h["prediction"],
            "Probability": f"{h['probability']*100:.1f}%",
            "Risk": h["risk_level"],
            "Income": h["applicant_income"],
            "Credit Score": h["credit_score"],
        }
        for h in reversed(st.session_state.history)
    ]
    st.dataframe(hist_display, use_container_width=True, hide_index=True)

st.markdown("---")
st.caption("⚠️ This tool provides an AI-generated estimate and is not a substitute for a formal loan decision.")
