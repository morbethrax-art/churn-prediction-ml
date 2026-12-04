---
title: Churn Risk Predictor
emoji: 📉
sdk: gradio
app_file: app.py
---
# Customer Churn Prediction

End-to-end machine-learning project: predict which telecom customers are about to leave, explain why, and turn it into an interactive app.

**Data:** IBM Telco Customer Churn — 7,043 customers, 20 features, 26.5% churn.

## Results (held-out 20% test set)
| Metric | Value |
|---|---|
| ROC-AUC | **0.84** |
| PR-AUC | 0.63 (baseline 0.27) |
| Churn recall | 75% at the tuned threshold |
| Churners caught by contacting the riskiest 20% of customers | **49%** |

Three models were compared with 5-fold stratified cross-validation (Logistic Regression 0.846, Random Forest 0.845, Gradient Boosting 0.839 ROC-AUC). The simplest, most explainable model won, so it was selected.

![ROC](reports/roc_curves.png)
![Drivers](reports/feature_importance.png)

## Key findings
- **Tenure** is by far the strongest signal: new customers churn most.
- **Month-to-month contracts** churn far more than 1- or 2-year contracts (see `reports/churn_by_contract.png`).
- Fiber-optic customers without online security or tech support are a high-risk group: a natural target for retention offers.

## What's inside
- `train.py`: cleaning (blank `TotalCharges` for new customers), feature engineering (`AvgMonthlySpend`), scikit-learn pipelines with scaling + one-hot encoding, CV model selection, F1-optimal threshold, permutation importance, charts
- `app.py`: Gradio app giving a churn probability, risk level, the top reasons for *that* customer (per-feature contributions) and a suggested retention action
- `metrics.json`, `reports/`: reproducible results

## Run
```bash
pip install -r requirements.txt
python train.py   # ~30 s, writes model.joblib + reports
python app.py
```
