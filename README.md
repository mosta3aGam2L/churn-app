# Customer Churn Prediction

Predicts which telecom customers are likely to leave, using Logistic Regression and a Streamlit web app.

## Results (20% test set)

| Metric | Score |
|---|---|
| Recall | 0.872 |
| Precision | 0.626 |
| F1 | 0.728 |
| Accuracy | 0.816 |
| ROC AUC | 0.912 |

Logistic Regression was chosen for its high recall and easy interpretation. Random Forest and Gradient Boosting reach a higher ROC AUC but catch fewer churners at the default threshold (see the notebook).

## Project structure

```
app.py                  Streamlit app
train.py                Trains and saves the model
src/config.py           Paths and column lists
src/preprocessing.py    Feature preparation shared by training and the app
data/                   Dataset
models/                 Saved model and metrics
notebooks/              Exploration and model comparison
```

## Run locally

Requires Python 3.12 or newer.

```bash
pip install -r requirements.txt
python train.py
streamlit run app.py
```

The notebook also needs `pip install jupyter matplotlib seaborn`.

## Data

Telecom Customer Churn dataset (7,043 customers, California). Only customers marked `Stayed` or `Churned` are used; `Joined` customers are excluded. `Churn Category` and `Churn Reason` are removed to avoid data leakage.

## Limitations

- The data is a single snapshot, so the model does not say when a customer will leave.
- Billing totals and tenure are measured at the time of the snapshot; check this before real business use.
- The risk score is not a calibrated probability (`class_weight="balanced"`).
- `Monthly Charge` contains some negative values that need checking at the source.
