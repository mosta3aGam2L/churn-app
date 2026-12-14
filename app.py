import joblib
import pandas as pd
import streamlit as st

from src.config import INTERNET_SERVICES, MODEL_PATH
from src.preprocessing import prepare_features

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📉",
    layout="centered",
    menu_items={"Get help": None, "Report a bug": None, "About": None},
)

st.markdown(
    """
    <style>
    #MainMenu, footer, header {visibility: hidden;}
    .block-container {max-width: 860px; padding-top: 2rem; padding-bottom: 3rem;}
    .hero {background: linear-gradient(135deg, #1E3A8A, #0F766E); border-radius: 18px;
           padding: 2rem; margin-bottom: 1.25rem; color: #FFFFFF;}
    .hero h1 {color: #FFFFFF; font-size: 2rem; margin: 0; padding: 0;}
    .hero p {color: #E2E8F0; margin: 0.5rem 0 0 0; font-size: 1.05rem;}
    .stTabs [data-baseweb="tab-list"] {gap: 0.5rem;}
    .stTabs [data-baseweb="tab"] {padding: 0.5rem 1rem; font-weight: 600;}
    .result {background: #FFFFFF; border-radius: 16px; padding: 1.5rem; margin: 0.5rem 0 1rem 0;
             border: 1px solid #E2E8F0; border-left: 8px solid var(--risk);}
    .result .label {color: #475569; font-size: 0.95rem;}
    .result .score {color: var(--risk); font-size: 3rem; font-weight: 700; line-height: 1.2;}
    .result .score span {color: #64748B; font-size: 1.1rem; font-weight: 500;}
    .result .verdict {color: #0F172A; font-size: 1.25rem; font-weight: 600; margin: 0.25rem 0 0.75rem 0;}
    .result .bar {background: #E2E8F0; border-radius: 99px; height: 12px; overflow: hidden;}
    .result .fill {background: var(--risk); height: 100%;}
    .result .action {color: #334155; margin-top: 1rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

SERVICE_HELP = {
    "Online Security": "Protection against online threats.",
    "Online Backup": "Cloud backup for the customer's files.",
    "Device Protection Plan": "Insurance for the internet equipment.",
    "Premium Tech Support": "Priority technical support.",
    "Streaming TV": "Uses the internet to stream TV.",
    "Streaming Movies": "Uses the internet to stream movies.",
    "Streaming Music": "Uses the internet to stream music.",
    "Unlimited Data": "Pays for unlimited internet data.",
}


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def yes_no(label, help_text, default="No"):
    options = ["No", "Yes"]
    return st.selectbox(label, options, index=options.index(default), help=help_text)


def predict_score(details):
    features = prepare_features(pd.DataFrame([details]))
    return float(load_model().predict_proba(features)[0, 1])


def find_improvements(details, score):
    changes = []
    for contract in ["One Year", "Two Year"]:
        if details["Contract"] == "Month-to-Month" or (
            details["Contract"] == "One Year" and contract == "Two Year"
        ):
            changes.append((f"Move to a {contract} contract", {"Contract": contract}))

    if details["Internet Service"] == "Yes":
        for service in ["Online Security", "Premium Tech Support", "Online Backup", "Device Protection Plan"]:
            if details[service] == "No":
                changes.append((f"Add {service}", {service: "Yes"}))

    results = []
    for title, change in changes:
        new_score = predict_score({**details, **change})
        if round(score * 100) - round(new_score * 100) >= 3:
            results.append(
                {
                    "Change": title,
                    "New score": round(new_score * 100),
                    "Points lower": round(score * 100) - round(new_score * 100),
                }
            )
    return sorted(results, key=lambda item: item["New score"])


def number(label, minimum, maximum, value, help_text):
    return st.number_input(
        f"{label} ({minimum:g} to {maximum:g})",
        min_value=minimum,
        max_value=maximum,
        value=value,
        help=help_text,
    )


st.markdown(
    """
    <div class="hero">
        <h1>Customer Churn Prediction</h1>
        <p>Find out whether a telecom customer is likely to leave the company.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.expander("ℹ️ How to use this app", expanded=False):
    st.markdown(
        """
        1. Fill in the **Customer** tab.
        2. Fill in the **Services** tab.
        3. Fill in the **Billing** tab.
        4. Click **Predict** to see the result.

        - The allowed range is written next to each number.
        - Hover over the **?** icon to see what a field means.
        - Fields you do not change keep their default values.
        - Money values are in US dollars.
        """
    )

if not MODEL_PATH.exists():
    st.error("The prediction service is not available right now.")
    st.stop()

customer = {}
personal, services, billing = st.tabs(["👤 1. Customer", "📶 2. Services", "💳 3. Billing"])

with personal, st.container(border=True):
    left, right = st.columns(2)
    with left:
        customer["Gender"] = st.selectbox("Gender", ["Female", "Male"], help="The customer's gender.")
        customer["Age"] = number("Age", 19, 80, 45, "Age in years.")
        customer["Married"] = yes_no("Married", "Is the customer married?")
    with right:
        customer["Number of Dependents"] = number(
            "Dependents", 0, 9, 0, "Children, parents or others who depend on the customer."
        )
        customer["Number of Referrals"] = number(
            "Referrals", 0, 11, 0, "How many people the customer has referred to the company."
        )
        customer["Tenure in Months"] = number(
            "Months with the company", 1, 72, 12, "How long the customer has been subscribed."
        )

with services, st.container(border=True):
    left, right = st.columns(2)
    with left:
        customer["Phone Service"] = yes_no("Phone Service", "Does the customer have a home phone line?", "Yes")
        if customer["Phone Service"] == "Yes":
            customer["Multiple Lines"] = yes_no("Multiple Lines", "More than one phone line?")
            customer["Avg Monthly Long Distance Charges"] = number(
                "Long distance per month", 0.0, 50.0, 20.0, "Average monthly long distance charges."
            )
        else:
            customer["Multiple Lines"] = "No Phone Service"
            customer["Avg Monthly Long Distance Charges"] = 0.0

        customer["Internet Service"] = yes_no("Internet Service", "Does the customer have internet?", "Yes")
        has_internet = customer["Internet Service"] == "Yes"
        if has_internet:
            customer["Internet Type"] = st.selectbox(
                "Internet Type", ["Fiber Optic", "Cable", "DSL"], help="The type of connection."
            )
            customer["Avg Monthly GB Download"] = number(
                "Download per month in GB", 0, 85, 20, "Average monthly download."
            )
        else:
            customer["Internet Type"] = "No Internet Service"
            customer["Avg Monthly GB Download"] = 0
    with right:
        if has_internet:
            for service in INTERNET_SERVICES:
                customer[service] = yes_no(service, SERVICE_HELP[service])
        else:
            st.info("Internet add-ons are hidden because the customer has no internet.")
            for service in INTERNET_SERVICES:
                customer[service] = "No"

with billing, st.container(border=True):
    left, right = st.columns(2)
    with left:
        customer["Contract"] = st.selectbox(
            "Contract", ["Month-to-Month", "One Year", "Two Year"], help="The length of the current contract."
        )
        customer["Offer"] = st.selectbox(
            "Last Offer",
            ["None", "Offer A", "Offer B", "Offer C", "Offer D", "Offer E"],
            help="The last marketing offer the customer accepted. Choose None if there is no offer.",
        )
        customer["Payment Method"] = st.selectbox(
            "Payment Method",
            ["Bank Withdrawal", "Credit Card", "Mailed Check"],
            help="How the customer pays the bill.",
        )
        customer["Paperless Billing"] = yes_no("Paperless Billing", "Are bills sent electronically?", "Yes")
    with right:
        customer["Monthly Charge"] = number(
            "Monthly Charge", 0.0, 120.0, 70.0, "What the customer pays for services each month."
        )
        customer["Total Charges"] = number(
            "Total Charges",
            0.0,
            8700.0,
            float(customer["Monthly Charge"] * customer["Tenure in Months"]),
            "Everything charged so far. Filled automatically as monthly charge x months.",
        )
        customer["Total Refunds"] = number("Total Refunds", 0.0, 50.0, 0.0, "Money returned to the customer.")
        customer["Total Extra Data Charges"] = number(
            "Extra Data Charges", 0.0, 150.0, 0.0, "Total paid for data above the plan."
        )

customer["Total Long Distance Charges"] = (
    customer["Avg Monthly Long Distance Charges"] * customer["Tenure in Months"]
)
customer["Total Revenue"] = (
    customer["Total Charges"]
    - customer["Total Refunds"]
    + customer["Total Extra Data Charges"]
    + customer["Total Long Distance Charges"]
)

if st.button("Predict", type="primary", width="stretch"):
    if any(value is None for value in customer.values()):
        st.warning("Please fill in all the fields before predicting.")
        st.stop()

    score = predict_score(customer)

    if score >= 0.5:
        color = "#DC2626"
        verdict = "High risk: this customer is likely to leave."
        action = "Contact the customer and review their plan and offers."
    else:
        color = "#15803D"
        verdict = "Low risk: this customer is likely to stay."
        action = "No urgent action is needed."

    st.markdown(
        f"""
        <div class="result" style="--risk: {color};">
            <div class="label">Churn risk score</div>
            <div class="score">{score * 100:.0f} <span>/ 100</span></div>
            <div class="verdict">{verdict}</div>
            <div class="bar"><div class="fill" style="width: {score * 100:.0f}%;"></div></div>
            <div class="action"><b>Suggested action:</b> {action}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption("The score is an estimate to help prioritise customers. It is not a certainty.")

    improvements = find_improvements(customer, score)
    if improvements:
        st.subheader("What could lower the risk?")
        st.dataframe(pd.DataFrame(improvements), hide_index=True, width="stretch")
        st.caption(
            "Each row shows the model score if only that item changed and the bill stayed the same. "
            "It is not a guarantee that the change will keep the customer."
        )

    report = pd.DataFrame([{**customer, "Churn risk score": round(score * 100), "Result": verdict}])
    st.download_button(
        "Download report (CSV)",
        report.to_csv(index=False),
        file_name="churn_report.csv",
        mime="text/csv",
        on_click="ignore",
        width="stretch",
    )
