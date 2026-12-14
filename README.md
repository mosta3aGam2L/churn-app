<div align="center">

# 📉 Customer Churn Prediction

**Spot the telecom customers who are likely to leave, before they do.**

[![Live Demo](https://img.shields.io/badge/Live_Demo-Open_App-0F766E?style=for-the-badge&logo=streamlit&logoColor=white)](https://churn-app1-prediction.streamlit.app)

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-3.0.5-150458?logo=pandas&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.68.0-FF4B4B?logo=streamlit&logoColor=white)

### 🔗 Live app: [churn-app1-prediction.streamlit.app](https://churn-app1-prediction.streamlit.app)

<img src="screenshot.png" alt="App screenshot" width="720">

</div>

---

## 📑 Contents

[The Problem](#-the-problem) · [Try It](#-try-it-in-30-seconds) · [Features](#-features) · [Results](#-results) · [How It Works](#-how-it-works) · [Tech Stack](#-tech-stack) · [Run Locally](#-run-locally) · [Limitations](#️-limitations)

## 🎯 The Problem

Losing a customer is costly. This project scores each customer by churn risk so a retention team knows **who to contact first** and **what to offer**.

## 🕹️ Try It in 30 Seconds

1. Open the [live app](https://churn-app1-prediction.streamlit.app).
2. Keep the default values and click **Predict**. The score is **84 / 100** (high risk).
3. Go to **Billing**, change **Contract** to **Two Year**, and click **Predict** again. The score drops to **31 / 100** (low risk).

## ✨ Features

- **Risk score** from 0 to 100 with a clear High or Low result
- **What-if analysis** showing which changes could lower the score
- **CSV report** download for each customer
- **Guided form** with allowed ranges and help for every field

## 📊 Results

Logistic Regression on a held-out test set (20% of 6,589 customers):

| Recall | Precision | F1 | Accuracy | ROC AUC |
|:---:|:---:|:---:|:---:|:---:|
| **87.2%** | 62.6% | 72.8% | 81.6% | 0.912 |

### Model comparison

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|:---:|:---:|:---:|:---:|:---:|
| Naive Bayes | 0.807 | 0.620 | 0.821 | 0.707 | 0.886 |
| **Logistic Regression** ✅ | 0.816 | 0.626 | **0.872** | 0.728 | 0.912 |
| Random Forest | 0.847 | 0.714 | 0.773 | **0.742** | 0.924 |
| Gradient Boosting | **0.862** | **0.812** | 0.668 | 0.733 | **0.930** |

**Why Logistic Regression?** It catches the most churners at the default threshold and is easy to explain. The trade-off is more false alarms.

## ⚙️ How It Works

```mermaid
flowchart LR
    A[Raw data] --> B[Cleaning and feature engineering]
    B --> C[Scaling and one-hot encoding]
    C --> D[Logistic Regression]
    D --> E[Saved pipeline]
    E --> F[Streamlit app]
```

- `Joined` customers are excluded because their outcome is unknown.
- `Churn Category` and `Churn Reason` are removed to prevent **data leakage**.
- Missing values are filled according to their meaning, for example no internet service.
- The same preparation code is used in training and in the app.

## 🧰 Tech Stack

| Layer | Tools |
|---|---|
| Data | pandas, NumPy |
| Modelling | scikit-learn (pipeline, Logistic Regression) |
| Analysis | Jupyter, Matplotlib, Seaborn |
| App | Streamlit |
| Hosting | Streamlit Community Cloud |

## 🚀 Run Locally

Requires Python 3.12 or newer. Run these from the project folder:

```bash
pip install -r requirements.txt
python train.py
streamlit run app.py
```

The notebook also needs `pip install jupyter matplotlib seaborn`.

## 📁 Project Structure

```text
├── app.py                  Streamlit app
├── train.py                Trains and saves the model
├── src/
│   ├── config.py           Paths and column lists
│   └── preprocessing.py    Feature preparation
├── data/                   Dataset
├── models/                 Saved model and metrics
├── notebooks/              Analysis and model comparison
└── requirements.txt
```

## ⚠️ Limitations

- The data is a single snapshot, so the model does not predict **when** a customer will leave.
- Tenure and billing totals need a timing check before real business use.
- The score ranks risk. It is not a calibrated probability.
- What-if results show model behaviour, not proven cause and effect.
- Some `Monthly Charge` values are negative and need checking at the source.