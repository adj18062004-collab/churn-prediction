"""
streamlit_app.py
------------------
Interactive Customer Churn & Retention Dashboard.

Run locally:
    pip install streamlit plotly pandas scikit-learn joblib
    streamlit run streamlit_app.py

Run on Google Colab:
    See the "Interactive Dashboard (Streamlit)" section of the companion
    notebook (Customer_Churn_Prediction_Dashboard.ipynb) for a ready-to-run
    Colab + pyngrok launch cell.

Expects these files in the same directory (produced by the notebook /
train_model.py):
    churn_model.pkl
    model_metadata.json
    telco_customer_churn.csv
"""

import json
import os

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

# --------------------------------------------------------------------------
# Page config & constants
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Customer Churn & Retention Dashboard",
    page_icon="📉",
    layout="wide",
)

DATA_PATH = "telco_customer_churn.csv"
MODEL_PATH = "churn_model.pkl"
METADATA_PATH = "model_metadata.json"

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
CATEGORICAL_FEATURES = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    return df


@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    metadata = {}
    if os.path.exists(METADATA_PATH):
        with open(METADATA_PATH) as f:
            metadata = json.load(f)
    return model, metadata


def risk_tier(prob: float) -> str:
    if prob >= 0.5:
        return "High"
    if prob >= 0.25:
        return "Medium"
    return "Low"


missing_files = [p for p in [DATA_PATH, MODEL_PATH] if not os.path.exists(p)]
if missing_files:
    st.error(
        "Missing required file(s): " + ", ".join(missing_files) + "\n\n"
        "Run the training notebook / `train_model.py` first, then place "
        "`churn_model.pkl`, `model_metadata.json`, and `telco_customer_churn.csv` "
        "in the same folder as this app."
    )
    st.stop()

df = load_data()
model, metadata = load_model()

# Score the whole book once, reused across tabs
scored_df = df.copy()
scored_df["churn_probability"] = model.predict_proba(df[ALL_FEATURES])[:, 1]
scored_df["risk_tier"] = scored_df["churn_probability"].apply(risk_tier)

# --------------------------------------------------------------------------
# Sidebar filters
# --------------------------------------------------------------------------
st.sidebar.title("📉 Churn Dashboard")
st.sidebar.caption(
    f"Model: **{metadata.get('model_name', 'N/A')}**  \n"
    f"Test ROC-AUC: **{metadata.get('test_roc_auc', 'N/A')}**"
)
st.sidebar.divider()
st.sidebar.subheader("Filters")

contract_filter = st.sidebar.multiselect(
    "Contract", options=sorted(df["Contract"].unique()), default=list(df["Contract"].unique())
)
internet_filter = st.sidebar.multiselect(
    "Internet Service", options=sorted(df["InternetService"].unique()),
    default=list(df["InternetService"].unique())
)
tenure_range = st.sidebar.slider(
    "Tenure (months)", int(df["tenure"].min()), int(df["tenure"].max()),
    (int(df["tenure"].min()), int(df["tenure"].max()))
)

filtered = scored_df[
    scored_df["Contract"].isin(contract_filter)
    & scored_df["InternetService"].isin(internet_filter)
    & scored_df["tenure"].between(*tenure_range)
]

# --------------------------------------------------------------------------
# Tabs
# --------------------------------------------------------------------------
tab_overview, tab_segments, tab_scoring, tab_predict = st.tabs(
    ["📊 Overview", "🔍 Segment Insights", "📋 High-Risk Customers", "🧮 Predict a Customer"]
)

# ---- Tab 1: Overview -------------------------------------------------------
with tab_overview:
    st.title("Customer Churn Overview")

    total = len(filtered)
    churned = (filtered["Churn"] == "Yes").sum()
    churn_rate = churned / total if total else 0
    high_risk = (filtered["risk_tier"] == "High").sum()
    at_risk_revenue = filtered.loc[filtered["risk_tier"] == "High", "MonthlyCharges"].sum()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers (filtered)", f"{total:,}")
    c2.metric("Historical Churn Rate", f"{churn_rate:.1%}")
    c3.metric("Predicted High-Risk Customers", f"{high_risk:,}")
    c4.metric("Monthly Revenue at High Risk", f"${at_risk_revenue:,.0f}")

    col1, col2 = st.columns(2)
    with col1:
        churn_counts = filtered["Churn"].value_counts().reset_index()
        churn_counts.columns = ["Churn", "Count"]
        fig = px.pie(churn_counts, names="Churn", values="Count", hole=0.5,
                     color="Churn", color_discrete_map={"Yes": "#E63946", "No": "#2E86AB"},
                     title="Historical Churn Split")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        risk_counts = filtered["risk_tier"].value_counts().reindex(["Low", "Medium", "High"]).reset_index()
        risk_counts.columns = ["Risk Tier", "Count"]
        fig = px.bar(risk_counts, x="Risk Tier", y="Count", color="Risk Tier",
                     color_discrete_map={"Low": "#2E86AB", "Medium": "#F4A261", "High": "#E63946"},
                     title="Model-Predicted Risk Tiers")
        st.plotly_chart(fig, use_container_width=True)

    fig = px.histogram(
        filtered, x="tenure", color="Churn", barmode="overlay", nbins=30,
        color_discrete_map={"Yes": "#E63946", "No": "#2E86AB"},
        title="Tenure Distribution by Churn Status"
    )
    st.plotly_chart(fig, use_container_width=True)

# ---- Tab 2: Segment insights -----------------------------------------------
with tab_segments:
    st.title("Segment-Level Churn Drivers")

    col1, col2 = st.columns(2)
    with col1:
        rate = filtered.groupby("Contract")["Churn"].apply(lambda s: (s == "Yes").mean()).reset_index()
        rate.columns = ["Contract", "Churn Rate"]
        fig = px.bar(rate, x="Contract", y="Churn Rate", color="Contract",
                     title="Churn Rate by Contract Type", text_auto=".1%")
        st.plotly_chart(fig, use_container_width=True)

        rate = filtered.groupby("PaymentMethod")["Churn"].apply(lambda s: (s == "Yes").mean()).reset_index()
        rate.columns = ["Payment Method", "Churn Rate"]
        fig = px.bar(rate.sort_values("Churn Rate"), x="Churn Rate", y="Payment Method", orientation="h",
                     title="Churn Rate by Payment Method", text_auto=".1%")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        rate = filtered.groupby("InternetService")["Churn"].apply(lambda s: (s == "Yes").mean()).reset_index()
        rate.columns = ["Internet Service", "Churn Rate"]
        fig = px.bar(rate, x="Internet Service", y="Churn Rate", color="Internet Service",
                     title="Churn Rate by Internet Service", text_auto=".1%")
        st.plotly_chart(fig, use_container_width=True)

        fig = px.box(filtered, x="Churn", y="MonthlyCharges", color="Churn",
                     color_discrete_map={"Yes": "#E63946", "No": "#2E86AB"},
                     title="Monthly Charges by Churn Status")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Add-on Services vs. Churn Rate")
    addons = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
              "StreamingTV", "StreamingMovies"]
    rows = []
    for addon in addons:
        sub = filtered[filtered[addon].isin(["Yes", "No"])]
        for val in ["Yes", "No"]:
            s = sub[sub[addon] == val]
            if len(s):
                rows.append({"Service": addon, "Subscribed": val,
                             "Churn Rate": (s["Churn"] == "Yes").mean()})
    addon_df = pd.DataFrame(rows)
    fig = px.bar(addon_df, x="Service", y="Churn Rate", color="Subscribed", barmode="group",
                 color_discrete_map={"Yes": "#2E86AB", "No": "#E63946"})
    st.plotly_chart(fig, use_container_width=True)

# ---- Tab 3: High-risk customer list ---------------------------------------
with tab_scoring:
    st.title("High-Risk Customer List")
    st.caption("Customers scored by the trained model, sorted by churn probability. "
               "Use this list to prioritize retention outreach.")

    min_prob = st.slider("Minimum churn probability", 0.0, 1.0, 0.5, 0.05)
    risk_table = (
        filtered[filtered["churn_probability"] >= min_prob]
        .sort_values("churn_probability", ascending=False)
        [["customerID", "Contract", "tenure", "MonthlyCharges", "InternetService",
          "PaymentMethod", "churn_probability", "risk_tier"]]
    )
    st.write(f"**{len(risk_table):,} customers** at or above {min_prob:.0%} predicted churn probability "
             f"— representing **${risk_table['MonthlyCharges'].sum():,.0f}/month** in revenue.")
    st.dataframe(
        risk_table.style.format({"churn_probability": "{:.1%}", "MonthlyCharges": "${:.2f}"}),
        use_container_width=True, height=450
    )
    csv = risk_table.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download high-risk list (CSV)", csv, "high_risk_customers.csv", "text/csv")

# ---- Tab 4: Single-customer prediction form --------------------------------
with tab_predict:
    st.title("Predict Churn for a Single Customer")
    st.caption("Fill in the customer's profile to get a live churn-risk score from the trained model.")

    with st.form("predict_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior = st.selectbox("Senior Citizen", ["No", "Yes"])
            partner = st.selectbox("Has Partner", ["No", "Yes"])
            dependents = st.selectbox("Has Dependents", ["No", "Yes"])
            tenure = st.slider("Tenure (months)", 0, 72, 12)
        with c2:
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            payment = st.selectbox("Payment Method", [
                "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
            ])
            paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
            internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
            phone = st.selectbox("Phone Service", ["Yes", "No"])
        with c3:
            monthly_charges = st.slider("Monthly Charges ($)", 18.0, 120.0, 70.0)
            total_charges = st.number_input("Total Charges ($)", 0.0, 10000.0, float(monthly_charges * tenure))
            multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
            tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
            online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])

        online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
        device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
        streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
        streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

        submitted = st.form_submit_button("Predict Churn Risk", type="primary")

    if submitted:
        record = pd.DataFrame([{
            "gender": gender, "SeniorCitizen": 1 if senior == "Yes" else 0,
            "Partner": partner, "Dependents": dependents, "tenure": tenure,
            "PhoneService": phone, "MultipleLines": multiple_lines,
            "InternetService": internet, "OnlineSecurity": online_security,
            "OnlineBackup": online_backup, "DeviceProtection": device_protection,
            "TechSupport": tech_support, "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies, "Contract": contract,
            "PaperlessBilling": paperless, "PaymentMethod": payment,
            "MonthlyCharges": monthly_charges, "TotalCharges": total_charges,
        }])[ALL_FEATURES]

        prob = float(model.predict_proba(record)[0, 1])
        tier = risk_tier(prob)
        color = {"High": "#E63946", "Medium": "#F4A261", "Low": "#2E86AB"}[tier]

        st.markdown(f"### Predicted churn probability: **{prob:.1%}**")
        st.markdown(
            f"<span style='background-color:{color}; color:white; padding:6px 14px; "
            f"border-radius:6px; font-weight:600;'>{tier} risk</span>",
            unsafe_allow_html=True,
        )

        if tier == "High":
            st.warning(
                "Recommended action: proactive retention outreach — offer a contract "
                "upgrade incentive or an autopay discount within the next billing cycle."
            )
        elif tier == "Medium":
            st.info("Recommended action: include in the next loyalty/engagement campaign.")
        else:
            st.success("Recommended action: no immediate intervention needed.")

st.sidebar.divider()
st.sidebar.caption("Built with Streamlit • scikit-learn model • synthetic telco dataset")
