"""Churn risk predictor — Gradio demo for the trained model (run train.py first)."""
import os
from pathlib import Path

import gradio as gr
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
B = joblib.load(ROOT / "model.joblib")
MODEL, THRESHOLD, OPTS = B["model"], B["threshold"], B["options"]


def explain(row: pd.DataFrame, k: int = 4):
    """Per-customer reasons: for linear models, coefficient x feature value contributions."""
    clf = MODEL.named_steps["clf"]
    if not hasattr(clf, "coef_"):
        return []
    pre = MODEL.named_steps["pre"]
    x = pre.transform(row)
    x = x.toarray()[0] if hasattr(x, "toarray") else np.asarray(x)[0]
    contrib = x * clf.coef_[0]
    names = pre.get_feature_names_out()
    order = np.argsort(-np.abs(contrib))
    out = []
    for i in order:
        if abs(contrib[i]) < 0.05 or (names[i].startswith("cat__") and x[i] == 0):
            continue
        label = names[i].split("__", 1)[1].replace("_", " = ", 1) if names[i].startswith("cat__") else f'{names[i].split("__", 1)[1]} = {row.iloc[0][names[i].split("__", 1)[1]]:g}'
        out.append((label, contrib[i]))
        if len(out) == k:
            break
    return out


def predict(tenure, monthly, contract, internet, payment, security, support, paperless, senior, partner, dependents):
    row = {c: OPTS[c][0] for c in OPTS}  # sensible defaults for fields not on the form
    row.update({"tenure": tenure, "MonthlyCharges": monthly, "TotalCharges": tenure * monthly,
                "AvgMonthlySpend": monthly, "SeniorCitizen": int(senior), "Contract": contract,
                "InternetService": internet, "PaymentMethod": payment, "OnlineSecurity": security,
                "TechSupport": support, "PaperlessBilling": paperless, "Partner": partner, "Dependents": dependents,
                "PhoneService": "Yes", "MultipleLines": "No"})
    df = pd.DataFrame([row])[B["columns"]]
    p = float(MODEL.predict_proba(df)[0, 1])
    level = "🔴 High risk" if p >= THRESHOLD else ("🟠 Medium risk" if p >= THRESHOLD * 0.6 else "🟢 Low risk")
    reasons = explain(df)
    md = f"## {level}\n### Churn probability: **{p:.0%}**\n(alert threshold {THRESHOLD:.0%})\n\n"
    if reasons:
        md += "**Why:**\n" + "\n".join(f"- {'⬆️ raises' if c > 0 else '⬇️ lowers'} risk: `{n}`" for n, c in reasons)
    if p >= THRESHOLD:
        md += "\n\n**Suggested action:** offer a discounted 1-year contract and a free tech-support add-on."
    return md


with gr.Blocks(title="Churn Risk Predictor") as demo:
    gr.Markdown("# 📉 Customer Churn Risk Predictor\nModel trained on 7,043 telecom customers (ROC-AUC 0.84 on held-out data). "
                "Enter a customer's details to see their churn risk and the main reasons.")
    with gr.Row():
        with gr.Column():
            tenure = gr.Slider(0, 72, 4, step=1, label="Tenure (months)")
            monthly = gr.Slider(18, 120, 85, label="Monthly charges ($)")
            contract = gr.Radio(OPTS["Contract"], value="Month-to-month", label="Contract")
            internet = gr.Radio(OPTS["InternetService"], value="Fiber optic", label="Internet service")
            payment = gr.Dropdown(OPTS["PaymentMethod"], value="Electronic check", label="Payment method")
        with gr.Column():
            security = gr.Radio(OPTS["OnlineSecurity"], value="No", label="Online security")
            support = gr.Radio(OPTS["TechSupport"], value="No", label="Tech support")
            paperless = gr.Radio(["Yes", "No"], value="Yes", label="Paperless billing")
            senior = gr.Checkbox(label="Senior citizen")
            partner = gr.Radio(["Yes", "No"], value="No", label="Partner")
            dependents = gr.Radio(["Yes", "No"], value="No", label="Dependents")
        out = gr.Markdown()
    inputs = [tenure, monthly, contract, internet, payment, security, support, paperless, senior, partner, dependents]
    gr.Button("Predict", variant="primary").click(predict, inputs, out)
    demo.load(predict, inputs, out)

if __name__ == "__main__":
    # 0.0.0.0 + $PORT so it also runs on hosts like Render; locally it opens on http://127.0.0.1:7860
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
