"""
Smart Lender - Flask Web Application
app.py

Routes:
  /            -> home.html (introduction)
  /predict     -> predict.html (input form)
  /submit      -> handles POST from form, runs prediction, renders submit.html
"""

import pickle

import numpy as np
import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Load trained model bundle (created by train_model.py)
# ---------------------------------------------------------------------------
MODEL_PATH = "rdf.pkl"
with open(MODEL_PATH, "rb") as f:
    bundle = pickle.load(f)

model = bundle["model"]
scaler = bundle["scaler"]
feature_columns = bundle["feature_columns"]
num_cols = bundle["num_cols"]
label_encoders = bundle["label_encoders"]
target_encoder = bundle["target_encoder"]


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/")
def home():
    return render_template("home.html")


@app.route("/predict")
def predict_form():
    return render_template("predict.html")


@app.route("/submit", methods=["POST"])
def submit():
    try:
        # ---- 1. Read form inputs ----
        form = request.form

        raw_input = {
            "Gender": form.get("Gender"),
            "Married": form.get("Married"),
            "Dependents": form.get("Dependents"),
            "Education": form.get("Education"),
            "Self_Employed": form.get("Self_Employed"),
            "ApplicantIncome": float(form.get("ApplicantIncome")),
            "CoapplicantIncome": float(form.get("CoapplicantIncome")),
            "LoanAmount": float(form.get("LoanAmount")),
            "Loan_Amount_Term": float(form.get("Loan_Amount_Term")),
            "Credit_History": float(form.get("Credit_History")),
            "Property_Area": form.get("Property_Area"),
        }

        # ---- 2. Input validation ----
        if raw_input["ApplicantIncome"] < 0 or raw_input["LoanAmount"] <= 0:
            return render_template(
                "submit.html",
                result="Invalid input",
                detail="Income and loan amount must be positive values.",
            )

        # ---- 3. Build feature vector (same encoding/order as training) ----
        row = {}
        row["Dependents"] = int(str(raw_input["Dependents"]).replace("3+", "3"))

        for col in ["Gender", "Married", "Education", "Self_Employed", "Property_Area"]:
            le = label_encoders[col]
            row[col] = le.transform([raw_input[col]])[0]

        # log-transform income/loan columns exactly as done in training
        row["ApplicantIncome"] = np.log1p(raw_input["ApplicantIncome"])
        row["CoapplicantIncome"] = np.log1p(raw_input["CoapplicantIncome"])
        row["LoanAmount"] = np.log1p(raw_input["LoanAmount"])
        row["Loan_Amount_Term"] = raw_input["Loan_Amount_Term"]
        row["Credit_History"] = raw_input["Credit_History"]

        # order columns exactly as during training
        input_df = pd.DataFrame([row])[feature_columns]

        # scale numeric columns using the fitted scaler
        input_df[num_cols] = scaler.transform(input_df[num_cols])

        # ---- 4. Predict ----
        prediction = model.predict(input_df)[0]
        proba = model.predict_proba(input_df)[0]
        label = target_encoder.inverse_transform([prediction])[0]

        confidence = round(max(proba) * 100, 1)
        approved = str(label).strip().upper() == "Y"

        result_text = "Loan Approved" if approved else "Loan Rejected"

        return render_template(
            "submit.html",
            result=result_text,
            approved=approved,
            confidence=confidence,
        )

    except Exception as e:
        return render_template(
            "submit.html",
            result="Error processing request",
            detail=str(e),
        )


if __name__ == "__main__":
    app.run(debug=True)