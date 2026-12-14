from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "telecom_customer_churn.csv"
MODEL_PATH = ROOT / "models" / "churn_model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"

INTERNET_SERVICES = [
    "Online Security",
    "Online Backup",
    "Device Protection Plan",
    "Premium Tech Support",
    "Streaming TV",
    "Streaming Movies",
    "Streaming Music",
    "Unlimited Data",
]

STREAMING_SERVICES = ["Streaming TV", "Streaming Movies", "Streaming Music"]

COUNTED_SERVICES = [
    "Phone Service",
    "Online Security",
    "Online Backup",
    "Device Protection Plan",
    "Premium Tech Support",
    *STREAMING_SERVICES,
]

BINARY_COLUMNS = [
    "Married",
    "Phone Service",
    "Internet Service",
    "Paperless Billing",
    *INTERNET_SERVICES,
]

NUMERIC_FEATURES = [
    "Age",
    "Number of Dependents",
    "Number of Referrals",
    "Tenure in Months",
    "Avg Monthly Long Distance Charges",
    "Avg Monthly GB Download",
    "Monthly Charge",
    "Total Charges",
    "Total Refunds",
    "Total Extra Data Charges",
    "Total Long Distance Charges",
    "Total Revenue",
    *BINARY_COLUMNS,
    "Total Services",
    "Streaming Services",
]

CATEGORICAL_FEATURES = [
    "Gender",
    "Offer",
    "Multiple Lines",
    "Internet Type",
    "Contract",
    "Payment Method",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
