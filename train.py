"""Train and evaluate customer-churn models on the IBM Telco dataset (7,043 customers).

Outputs: model.joblib, metrics.json, reports/*.png
"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, average_precision_score, classification_report,
                             f1_score, precision_recall_curve, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
ROOT = Path(__file__).parent
(ROOT / "reports").mkdir(exist_ok=True)

# ------------------------------------------------------------------ data
df = pd.read_csv(ROOT / "data" / "telco_churn.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)  # 11 blank = new customers
df = df.drop(columns=["customerID"])
y = (df.pop("Churn") == "Yes").astype(int)
df["AvgMonthlySpend"] = df["TotalCharges"] / df["tenure"].clip(lower=1)  # engineered feature

NUM = ["tenure", "MonthlyCharges", "TotalCharges", "AvgMonthlySpend", "SeniorCitizen"]
CAT = [c for c in df.columns if c not in NUM]
print(f"{len(df)} customers, churn rate {y.mean():.1%}")

X_train, X_test, y_train, y_test = train_test_split(df, y, test_size=0.2, stratify=y, random_state=SEED)

pre = ColumnTransformer([("num", StandardScaler(), NUM),
                         ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])
candidates = {
    "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced", C=0.5),
    "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced",
                                            random_state=SEED, n_jobs=1),
    "Gradient Boosting": HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, max_leaf_nodes=15,
                                                        class_weight="balanced", random_state=SEED),
}

# ------------------------------------------------------------------ model selection (5-fold CV on train only)
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
cv_scores = {}
for name, clf in candidates.items():
    s = cross_val_score(Pipeline([("pre", pre), ("clf", clf)]), X_train, y_train, cv=cv, scoring="roc_auc")
    cv_scores[name] = (s.mean(), s.std())
    print(f"{name:20s} CV ROC-AUC {s.mean():.3f} ± {s.std():.3f}")
best_name = max(cv_scores, key=lambda k: cv_scores[k][0])
model = Pipeline([("pre", pre), ("clf", candidates[best_name])]).fit(X_train, y_train)
print("Selected:", best_name)

# ------------------------------------------------------------------ threshold tuned for F1 on train (out-of-fold would be stricter)
p_train = model.predict_proba(X_train)[:, 1]
prec, rec, thr = precision_recall_curve(y_train, p_train)
f1 = 2 * prec * rec / (prec + rec + 1e-9)
threshold = float(thr[np.argmax(f1[:-1])])

# ------------------------------------------------------------------ held-out test evaluation
p = model.predict_proba(X_test)[:, 1]
pred = (p >= threshold).astype(int)
metrics = {
    "model": best_name,
    "cv_roc_auc": {k: round(v[0], 4) for k, v in cv_scores.items()},
    "test_roc_auc": round(roc_auc_score(y_test, p), 4),
    "test_pr_auc": round(average_precision_score(y_test, p), 4),
    "test_f1": round(f1_score(y_test, pred), 4),
    "threshold": round(threshold, 3),
    "baseline_churn_rate": round(float(y.mean()), 4),
}
report = classification_report(y_test, pred, target_names=["Stays", "Churns"], output_dict=True)
metrics["churn_recall"] = round(report["Churns"]["recall"], 4)
metrics["churn_precision"] = round(report["Churns"]["precision"], 4)
# Business view: top 20% riskiest customers — what share of all churners do we catch?
top = np.argsort(-p)[: int(0.2 * len(p))]
metrics["churners_caught_in_top_20pct"] = round(float(y_test.iloc[top].sum() / y_test.sum()), 4)
print(json.dumps(metrics, indent=2))

# ------------------------------------------------------------------ explainability: permutation importance on raw columns
imp = permutation_importance(model, X_test, y_test, scoring="roc_auc", n_repeats=5, random_state=SEED, n_jobs=1)
importances = pd.Series(imp.importances_mean, index=X_test.columns).sort_values(ascending=False)
metrics["top_drivers"] = {k: round(v, 4) for k, v in importances.head(8).items()}

# ------------------------------------------------------------------ charts
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})

fig, ax = plt.subplots(figsize=(5.5, 4.5))
for name, clf in candidates.items():
    m = model if name == best_name else Pipeline([("pre", pre), ("clf", clf)]).fit(X_train, y_train)
    RocCurveDisplay.from_estimator(m, X_test, y_test, name=name, ax=ax, curve_kwargs={"lw": 2 if name == best_name else 1.2})
ax.plot([0, 1], [0, 1], "--", color="#bbb", lw=1)
ax.set_title("ROC curves on held-out test set")
fig.tight_layout(); fig.savefig(ROOT / "reports" / "roc_curves.png")

fig, ax = plt.subplots(figsize=(4.5, 4))
ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=["Stays", "Churns"], cmap="Purples", ax=ax, colorbar=False)
ax.set_title(f"Confusion matrix (threshold {threshold:.2f})")
fig.tight_layout(); fig.savefig(ROOT / "reports" / "confusion_matrix.png")

fig, ax = plt.subplots(figsize=(6, 4))
importances.head(10)[::-1].plot.barh(ax=ax, color="#7c5cff")
ax.set_xlabel("Drop in ROC-AUC when feature is shuffled")
ax.set_title("What drives churn (permutation importance)")
fig.tight_layout(); fig.savefig(ROOT / "reports" / "feature_importance.png")

fig, ax = plt.subplots(figsize=(6, 3.6))
rates = df.assign(churn=y).groupby("Contract")["churn"].mean().sort_values()
rates.plot.bar(ax=ax, color=["#22d3a6", "#f5b544", "#ff5c7a"], rot=0)
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax.set_ylabel("Churn rate"); ax.set_xlabel(""); ax.set_title("Churn rate by contract type")
fig.tight_layout(); fig.savefig(ROOT / "reports" / "churn_by_contract.png")

joblib.dump({"model": model, "threshold": threshold, "columns": list(df.columns), "num": NUM, "cat": CAT,
             "options": {c: sorted(df[c].unique().tolist()) for c in CAT}}, ROOT / "model.joblib")
(ROOT / "metrics.json").write_text(json.dumps(metrics, indent=2))
print("Saved model.joblib, metrics.json and reports/")
