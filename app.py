

import matplotlib.pyplot as plt
import streamlit as st
import pandas as pd
import seaborn as sns
import joblib

# Load trained Machine Learning model
model = joblib.load("model/churn_model.pkl")

# Load Dataset
df = pd.read_excel(
    "dataset/Telco_customer_churn.xlsx",
    engine="openpyxl"
)

# Convert Total Charges into numeric
df["Total Charges"] = pd.to_numeric(
    df["Total Charges"],
    errors="coerce"
)

# =====================================
# PAGE CONFIGURATION
# =====================================


st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================
# SIDEBAR NAVIGATION
# =====================================

with st.sidebar:

    st.markdown("## 📊 Churn Analytics")
    st.caption("Customer Intelligence Dashboard")

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "🏠 Dashboard",
            "🔮 Customer Prediction",
            "ℹ️ About Project"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("### 🛠️ Technologies")

    st.write("🐍 Python")
    st.write("🐼 Pandas")
    st.write("🤖 Scikit-learn")
    st.write("📊 Streamlit")
    st.write("📈 Matplotlib & Seaborn")

    st.divider()

    st.caption("Developed as a Machine Learning Project ❤️")


# =====================================
# CUSTOM CSS
# =====================================

st.markdown("""
<style>

/* Main Background */
.stApp,
[data-testid="stAppViewContainer"] {
    background-color: #f4f7fc !important;
    color: #1e293b !important;
}

/* Main Container */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1400px;
}

/* Headings */
h1, h2, h3, h4 {
    color: #17365D !important;
}

/* Normal Text */
p, label,
[data-testid="stWidgetLabel"] p,
[data-testid="stMarkdownContainer"] p {
    color: #334155 !important;
}

/* Input Fields */
div[data-baseweb="select"] > div {
    background-color: white !important;
    color: #1e293b !important;
    border-color: #cbd5e1 !important;
}

/* Input Text */
input {
    background-color: white !important;
    color: #1e293b !important;
}

/* Number Input */
div[data-baseweb="input"] > div {
    background-color: white !important;
    border-color: #cbd5e1 !important;
}

/* Selectbox Text */
[data-baseweb="select"] span {
    color: #1e293b !important;
}

/* Predict Button */
div.stButton > button,
div[data-testid="stFormSubmitButton"] button {
    background-color: #2563eb !important;
    color: white !important;
    border-radius: 8px;
    height: 48px;
    font-size: 16px;
    font-weight: bold;
    border: none;
}

/* Button Hover */
div.stButton > button:hover,
div[data-testid="stFormSubmitButton"] button:hover {
    background-color: #1d4ed8 !important;
    color: white !important;
}

/* Metric Cards */
div[data-testid="stMetric"] {
    background-color: white !important;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #e2e8f0;
}

/* Metric Values */
div[data-testid="stMetricValue"] {
    color: #17365D !important;
}

/* Form */
[data-testid="stForm"] {
    background-color: white !important;
    padding: 15px;
    border-radius: 12px;
    border: 1px solid #e2e8f0;
}

.block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 2rem;
    margin-left: auto;
    margin-right: auto;
}


[data-testid="stSidebar"] {
    background-color: #1E1E2F;
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] li {
    color: #FFFFFF !important;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #4FC3F7 !important;
}

</style>
""", unsafe_allow_html=True)

# =====================================
# HEADER
# =====================================

st.title("📊 Customer Churn Prediction")

st.markdown(
    '<p class="subtitle">Predict customer behavior using Machine Learning</p>',
    unsafe_allow_html=True
)

st.divider()


# =====================================
# CUSTOMER CHURN ANALYTICS DASHBOARD
# =====================================

@st.cache_data
def load_dashboard_data():
    data = pd.read_excel(
        "dataset/Telco_customer_churn.xlsx",
        engine="openpyxl"
    )
    return data


dashboard_df = load_dashboard_data()

st.divider()

st.subheader("📊 Business Overview")

# Calculate Customer Statistics

total_customers = len(dashboard_df)

churned_customers = int(
    (dashboard_df["Churn Value"] == 1).sum()
)

active_customers = int(
    (dashboard_df["Churn Value"] == 0).sum()
)

churn_rate = (
    churned_customers / total_customers * 100
    if total_customers > 0 else 0
)

# Display KPI Cards

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "👥 Total Customers",
        f"{total_customers:,}"
    )

with col2:
    st.metric(
        "🔴 Churned Customers",
        f"{churned_customers:,}"
    )

with col3:
    st.metric(
        "🟢 Active Customers",
        f"{active_customers:,}"
    )

with col4:
    st.metric(
        "📉 Churn Rate",
        f"{churn_rate:.2f}%"
    )

st.divider()


# =====================================
# CHURN DISTRIBUTION CHART
# =====================================

st.markdown("### 📈 Customer Churn Distribution")

fig, ax = plt.subplots(figsize=(8, 4))

bars = ax.bar(
    ["Active Customers", "Churned Customers"],
    [active_customers, churned_customers],
    color=["#22C55E", "#EF4444"],
    width=0.5
)

ax.set_title(
    "Active vs Churned Customers",
    fontsize=14,
    fontweight="bold"
)

ax.set_ylabel("Number of Customers")

ax.bar_label(
    bars,
    fmt="%.0f",
    padding=5
)

ax.set_facecolor("white")
fig.patch.set_facecolor("white")

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()

st.pyplot(fig)
plt.close(fig)


# =====================================
# CONTRACT-WISE CHURN RATE
# =====================================

st.markdown("### 📋 Contract-wise Churn Rate")

contract_churn = (
    dashboard_df.groupby("Contract")["Churn Value"]
    .mean()
    .mul(100)
    .round(2)
)

fig, ax = plt.subplots(figsize=(8, 4))

bars = ax.bar(
    contract_churn.index,
    contract_churn.values,
    color=["#3B82F6", "#8B5CF6", "#14B8A6"]
)

ax.set_title(
    "Churn Rate by Contract Type",
    fontsize=14,
    fontweight="bold"
)

ax.set_ylabel("Churn Rate (%)")

ax.bar_label(
    bars,
    fmt="%.2f%%",
    padding=5
)

ax.set_ylim(0, 100)

ax.set_facecolor("white")
fig.patch.set_facecolor("white")

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()

st.pyplot(fig)
plt.close(fig)


# =====================================
# CONTRACT ANALYSIS
# =====================================

st.markdown("### 📋 Contract-wise Churn Rate")

contract_churn = (
    dashboard_df.groupby("Contract")["Churn Value"]
    .mean()
    .mul(100)
    .round(2)
    .rename("Churn Rate (%)")
)


st.caption(
    "Business insights are calculated from the "
    "Telco Customer Churn dataset."
)


# =================================
# GENDER VS CHURN ANALYSIS
# =================================

st.divider()

st.markdown("### 👥 Gender-wise Churn Analysis")

gender_churn = (
    df.groupby("Gender")["Churn Value"]
    .mean() * 100
)

fig, ax = plt.subplots(figsize=(8, 4))

bars = ax.bar(
    gender_churn.index,
    gender_churn.values,
    color=["#3B82F6", "#EC4899"],
    width=0.5
)

ax.set_title("Churn Rate by Gender", fontsize=14, fontweight="bold")
ax.set_xlabel("Gender")
ax.set_ylabel("Churn Rate (%)")
ax.set_ylim(0, 50)

for bar in bars:
    height = bar.get_height()
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        height + 1,
        f"{height:.2f}%",
        ha="center",
        fontweight="bold"
    )

st.pyplot(fig)
plt.close(fig)


# =====================================
# MONTHLY CHARGES VS CHURN ANALYSIS
# =====================================

st.divider()

st.markdown("### 💰 Monthly Charges vs Churn")

fig, ax = plt.subplots(figsize=(8, 4))

sns.boxplot(
    data=df,
    x="Churn Value",
    y="Monthly Charges",
    hue="Churn Value",
    palette=["#22C55E", "#EF4444"],
    legend=False,
    ax=ax
)

ax.set_title(
    "Monthly Charges vs Customer Churn",
    fontsize=14,
    fontweight="bold"
)

ax.set_xlabel("Churn (0 = Stay, 1 = Churn)")
ax.set_ylabel("Monthly Charges ($)")

st.pyplot(fig)
plt.close(fig)


# =====================================
# TENURE VS CHURN ANALYSIS
# =====================================

st.divider()

st.markdown("### 📅 Customer Tenure vs Churn")

fig, ax = plt.subplots(figsize=(8, 4))

sns.boxplot(
    data=df,
    x="Churn Value",
    y="Tenure Months",
    hue="Churn Value",
    palette=["#22C55E", "#EF4444"],
    legend=False,
    ax=ax
)

ax.set_title(
    "Customer Tenure vs Churn",
    fontsize=14,
    fontweight="bold"
)

ax.set_xlabel("Churn (0 = Stay, 1 = Churn)")
ax.set_ylabel("Tenure (Months)")

st.pyplot(fig)
plt.close(fig)


# =====================================
# PAYMENT METHOD VS CHURN ANALYSIS
# =====================================

st.divider()

st.markdown("### 💳 Payment Method vs Churn")

payment_churn = (
    df.groupby("Payment Method")["Churn Value"]
    .mean() * 100
).sort_values(ascending=False)

fig, ax = plt.subplots(figsize=(9, 5))

bars = ax.bar(
    payment_churn.index,
    payment_churn.values,
    color="#6366F1"
)

ax.set_title(
    "Churn Rate by Payment Method",
    fontsize=14,
    fontweight="bold"
)

ax.set_xlabel("Payment Method")
ax.set_ylabel("Churn Rate (%)")
ax.tick_params(axis="x", rotation=20)

for bar in bars:
    height = bar.get_height()
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        height + 1,
        f"{height:.2f}%",
        ha="center",
        fontsize=9
    )

plt.tight_layout()

st.pyplot(fig)
plt.close(fig)


# =====================================
# CUSTOMER BUSINESS INSIGHTS
# =====================================

st.divider()

st.markdown("## 💡 Customer Business Insights")

col1, col2 = st.columns(2)

with col1:
    st.info(
        "📋 **Contract Insight**\n\n"
        "Month-to-month customers have a higher "
        "churn rate compared to yearly contracts."
    )

    st.warning(
        "💳 **Payment Insight**\n\n"
        "Analyze payment methods to identify "
        "customers who may need retention support."
    )

with col2:
    st.success(
        "👥 **Gender Insight**\n\n"
        "Male and female customers have nearly "
        "similar churn rates."
    )

    st.info(
        "📅 **Tenure Insight**\n\n"
        "Monitor customers with shorter tenure "
        "to identify possible churn risks."
    )


# =====================================
# CUSTOMER INFORMATION
# =====================================

st.subheader("👤 Customer Information")

with st.form("customer_form"):

    col1, col2, col3 = st.columns(3)

    # COLUMN 1

    with col1:

        st.markdown("### Personal Details")

        gender = st.selectbox(
            "Gender", ["Male", "Female"]
        )

        senior = st.selectbox(
            "Senior Citizen", ["No", "Yes"]
        )

        partner = st.selectbox(
            "Partner", ["No", "Yes"]
        )

        dependents = st.selectbox(
            "Dependents", ["No", "Yes"]
        )

        tenure = st.number_input(
            "Tenure Months", 0, 72, 12
        )

        phone = st.selectbox(
            "Phone Service", ["Yes", "No"]
        )

        multiple = st.selectbox(
            "Multiple Lines",
            ["No", "Yes", "No phone service"]
        )

    # COLUMN 2

    with col2:

        st.markdown("### Internet Services")

        internet = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

        security = st.selectbox(
            "Online Security",
            ["No", "Yes", "No internet service"]
        )

        backup = st.selectbox(
            "Online Backup",
            ["No", "Yes", "No internet service"]
        )

        protection = st.selectbox(
            "Device Protection",
            ["No", "Yes", "No internet service"]
        )

        support = st.selectbox(
            "Tech Support",
            ["No", "Yes", "No internet service"]
        )

        tv = st.selectbox(
            "Streaming TV",
            ["No", "Yes", "No internet service"]
        )

        movies = st.selectbox(
            "Streaming Movies",
            ["No", "Yes", "No internet service"]
        )

    # COLUMN 3

    with col3:

        st.markdown("### Billing Details")

        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"]
        )

        paperless = st.selectbox(
            "Paperless Billing",
            ["Yes", "No"]
        )

        payment = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

        monthly = st.number_input(
            "Monthly Charges",
            min_value=0.0,
            max_value=150.0,
            value=70.0
        )

        total = st.number_input(
            "Total Charges",
            min_value=0.0,
            max_value=10000.0,
            value=840.0
        )

    st.divider()

    predict_button = st.form_submit_button(
        "🔍 Predict Customer Churn",
        use_container_width=True
    )

# =====================================
# PREDICTION
# =====================================

if predict_button:

    customer = pd.DataFrame([{

        "Gender": gender,
        "Senior Citizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "Tenure Months": tenure,
        "Phone Service": phone,
        "Multiple Lines": multiple,
        "Internet Service": internet,
        "Online Security": security,
        "Online Backup": backup,
        "Device Protection": protection,
        "Tech Support": support,
        "Streaming TV": tv,
        "Streaming Movies": movies,
        "Contract": contract,
        "Paperless Billing": paperless,
        "Payment Method": payment,
        "Monthly Charges": monthly,
        "Total Charges": total

    }])

    prediction = model.predict(customer)[0]

    probability = model.predict_proba(customer)[0]

    classes = list(model.classes_)

    churn_probability = probability[classes.index(1)] * 100

    stay_probability = probability[classes.index(0)] * 100

 
    # =================================
    # PROFESSIONAL PREDICTION DASHBOARD
    # =================================

    st.divider()

    st.subheader("📊 Customer Churn Analysis")

    # Risk Classification
    if churn_probability < 30:
        risk_level = "LOW RISK"
        risk_color = "#16a34a"
        risk_message = "Customer is less likely to leave."

    elif churn_probability < 60:
        risk_level = "MEDIUM RISK"
        risk_color = "#d97706"
        risk_message = "Customer needs attention."

    else:
        risk_level = "HIGH RISK"
        risk_color = "#dc2626"
        risk_message = "Customer has a high churn probability."

    # =================================
    # PROBABILITY CARDS
    # =================================

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "🔴 Churn Probability",
            f"{churn_probability:.2f}%"
        )

    with col2:
        st.metric(
            "🟢 Stay Probability",
            f"{stay_probability:.2f}%"
        )

    with col3:
        st.markdown(
            f"""
            <div style="
                background:white;
                padding:15px;
                border-radius:12px;
                border:1px solid #e2e8f0;
                min-height:105px;
            ">
                <p style="color:#64748b;font-size:14px;">
                    Customer Risk Level
                </p>
                <h2 style="color:{risk_color};margin:0;">
                    {risk_level}
                </h2>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.write("")

    # =================================
    # DOUGHNUT CHART
    # =================================

    st.markdown("### 📈 Churn vs Stay Analysis")

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 3.5))

    ax.pie(
        [churn_probability, stay_probability],
        labels=["Churn", "Stay"],
        autopct="%1.1f%%",
        startangle=90,
        colors=["#ef4444", "#22c55e"],
        wedgeprops={
            "width": 0.4,
            "edgecolor": "white"
        },
        textprops={"fontsize": 11}
    )

    ax.set_title(
        "Customer Probability Distribution",
        fontsize=13,
        fontweight="bold"
    )

    fig.patch.set_facecolor("white")

    st.pyplot(fig, use_container_width=False)

    plt.close(fig)

    # =================================
    # RISK ANALYSIS
    # =================================

    st.markdown("### 🎯 Customer Risk Analysis")

    st.progress(
        min(100, max(0, int(round(churn_probability)))),
        text=f"Churn Risk: {churn_probability:.2f}%"
    )

    st.markdown(
        f"""
        <div style="
            background:white;
            padding:18px;
            border-radius:12px;
            border-left:5px solid {risk_color};
            border-top:1px solid #e2e8f0;
            border-right:1px solid #e2e8f0;
            border-bottom:1px solid #e2e8f0;
        ">
            <h3 style="color:{risk_color};margin-top:0;">
                {risk_level}
            </h3>
            <p style="color:#334155;">
                {risk_message}
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # =================================
    # RETENTION RECOMMENDATION
    # =================================

    st.markdown("### 💡 Customer Retention Recommendation")

    if churn_probability >= 60:

        st.error(
            "High Priority: Contact this customer and "
            "understand their concerns."
        )

        st.write(
            "- Offer suitable retention discounts."
        )
        st.write(
            "- Provide better customer support."
        )
        st.write(
            "- Review contract and payment concerns."
        )

    elif churn_probability >= 30:

        st.warning(
            "Medium Priority: Take preventive action "
            "to improve customer satisfaction."
        )

        st.write(
            "- Send personalized offers."
        )
        st.write(
            "- Collect customer feedback."
        )
        st.write(
            "- Monitor service satisfaction."
        )

    else:

        st.success(
            "Low Priority: Continue providing good "
            "customer service."
        )

        st.write(
            "- Maintain service quality."
        )
        st.write(
            "- Build long-term customer relationships."
        )
        st.write(
            "- Monitor customer satisfaction."
        )

    # =================================
    # FOOTER
    # =================================

    st.caption(
        "Note: Predictions are generated using a trained "
        "Logistic Regression model. Risk categories use "
        "custom probability thresholds and are not "
        "independently trained model outputs."
    )

    