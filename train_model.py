"""
Smart Lender - Loan Eligibility Prediction
train_model.py

This script:
1. Loads the loan eligibility dataset
2. Performs EDA (saves plots to eda_outputs/)
3. Preprocesses the data (missing values, encoding, outliers, SMOTE, scaling)
4. Trains 4 classifiers: Decision Tree, Random Forest, KNN, XGBoost
5. Evaluates each model and selects the best one
6. Saves the best model + the scaler + column order to rdf.pkl

Dataset: Loan Prediction dataset (614 rows, 13 columns).
Download from:
  https://www.kaggle.com/datasets/ninzaami/loan-predication
  or
  https://raw.githubusercontent.com/shrikant-temburwar/Loan-Prediction-Dataset/master/train_ctrUa4K.csv

Place the CSV in this folder and name it: loan_data.csv
"""

import os
import pickle
import warnings

import matplotlib
matplotlib.use("Agg")  # no GUI needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

DATA_PATH = "loan_data.csv"
EDA_DIR = "eda_outputs"
MODEL_PATH = "rdf.pkl"

os.makedirs(EDA_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------------------------
def load_data(path=DATA_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Could not find '{path}'. Download the Loan Prediction dataset "
            "and save it as loan_data.csv in this folder."
        )
    df = pd.read_csv(path)
    print(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    print(df.head())
    return df


# ---------------------------------------------------------------------------
# 2. EXPLORATORY DATA ANALYSIS
# ---------------------------------------------------------------------------
def run_eda(df):
    print("\nRunning EDA... plots saved to", EDA_DIR)

    # Countplot: Loan_Status distribution
    plt.figure(figsize=(5, 4))
    sns.countplot(x="Loan_Status", data=df)
    plt.title("Loan Status Distribution")
    plt.savefig(f"{EDA_DIR}/loan_status_countplot.png", bbox_inches="tight")
    plt.close()

    # Countplots for key categorical features vs Loan_Status
    cat_cols = ["Gender", "Married", "Education", "Self_Employed", "Property_Area"]
    for col in cat_cols:
        if col in df.columns:
            plt.figure(figsize=(5, 4))
            sns.countplot(x=col, hue="Loan_Status", data=df)
            plt.title(f"{col} vs Loan Status")
            plt.savefig(f"{EDA_DIR}/{col}_vs_loanstatus.png", bbox_inches="tight")
            plt.close()

    # Distribution plots for numeric features
    num_cols = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount"]
    for col in num_cols:
        if col in df.columns:
            plt.figure(figsize=(5, 4))
            sns.histplot(df[col].dropna(), kde=True)
            plt.title(f"Distribution of {col}")
            plt.savefig(f"{EDA_DIR}/{col}_distribution.png", bbox_inches="tight")
            plt.close()

    # Correlation heatmap (numeric columns only)
    plt.figure(figsize=(8, 6))
    numeric_df = df.select_dtypes(include=[np.number])
    sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Correlation Heatmap")
    plt.savefig(f"{EDA_DIR}/correlation_heatmap.png", bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 3. PREPROCESSING
# ---------------------------------------------------------------------------
def preprocess(df):
    df = df.copy()

    # Drop identifier column if present
    if "Loan_ID" in df.columns:
        df = df.drop("Loan_ID", axis=1)

    # ---- Handle missing values ----
    # Numerical -> mean
    for col in ["LoanAmount", "Loan_Amount_Term", "Credit_History"]:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].mean())

    # Categorical -> mode
    for col in ["Gender", "Married", "Dependents", "Self_Employed"]:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].mode()[0])

    # ---- Clean Dependents ("3+" -> 3) ----
    if "Dependents" in df.columns:
        df["Dependents"] = df["Dependents"].astype(str).str.replace("3+", "3", regex=False)
        df["Dependents"] = df["Dependents"].astype(int)

    # ---- Outlier handling: log-transform skewed income/loan columns ----
    for col in ["ApplicantIncome", "CoapplicantIncome", "LoanAmount"]:
        if col in df.columns:
            df[col] = np.log1p(df[col])  # log(1 + x), handles zeros safely

    # ---- Encode categorical variables ----
    label_encoders = {}
    cat_cols = ["Gender", "Married", "Education", "Self_Employed", "Property_Area"]
    for col in cat_cols:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            label_encoders[col] = le

    # Target variable
    target_le = LabelEncoder()
    df["Loan_Status"] = target_le.fit_transform(df["Loan_Status"])  # N=0, Y=1

    return df, label_encoders, target_le


# ---------------------------------------------------------------------------
# 4. TRAIN / EVALUATE MODELS
# ---------------------------------------------------------------------------
def train_and_evaluate(df):
    X = df.drop("Loan_Status", axis=1)
    y = df["Loan_Status"]
    feature_columns = list(X.columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Balance training data with SMOTE (train set only, never touch test set)
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

    # Scale numeric features (fit on training data only)
    scaler = StandardScaler()
    num_cols = [c for c in ["ApplicantIncome", "CoapplicantIncome", "LoanAmount",
                             "Loan_Amount_Term", "Credit_History"] if c in X.columns]
    X_train_res[num_cols] = scaler.fit_transform(X_train_res[num_cols])
    X_test_scaled = X_test.copy()
    X_test_scaled[num_cols] = scaler.transform(X_test_scaled[num_cols])

    models = {
        "Decision Tree": DecisionTreeClassifier(random_state=42, max_depth=6),
        "Random Forest": RandomForestClassifier(random_state=42, n_estimators=200),
        "KNN": KNeighborsClassifier(n_neighbors=7),
        "XGBoost": XGBClassifier(
            random_state=42, eval_metric="logloss", use_label_encoder=False
        ),
    }

    results = {}
    trained_models = {}

    print("\n" + "=" * 60)
    print("MODEL TRAINING & EVALUATION")
    print("=" * 60)

    for name, model in models.items():
        model.fit(X_train_res, y_train_res)
        trained_models[name] = model

        train_acc = accuracy_score(y_train_res, model.predict(X_train_res))
        test_acc = accuracy_score(y_test, model.predict(X_test_scaled))
        cv_scores = cross_val_score(model, X_train_res, y_train_res, cv=5)

        results[name] = {
            "train_acc": train_acc,
            "test_acc": test_acc,
            "cv_mean": cv_scores.mean(),
        }

        print(f"\n--- {name} ---")
        print(f"Train Accuracy: {train_acc:.4f}")
        print(f"Test Accuracy:  {test_acc:.4f}")
        print(f"CV Mean (5-fold): {cv_scores.mean():.4f}")
        print("Confusion Matrix:")
        print(confusion_matrix(y_test, model.predict(X_test_scaled)))
        print("Classification Report:")
        print(classification_report(y_test, model.predict(X_test_scaled)))

    # Select best model by test accuracy
    best_name = max(results, key=lambda k: results[k]["test_acc"])
    best_model = trained_models[best_name]
    print("\n" + "=" * 60)
    print(f"BEST MODEL: {best_name} (Test Accuracy: {results[best_name]['test_acc']:.4f})")
    print("=" * 60)

    return best_model, best_name, scaler, feature_columns, num_cols


# ---------------------------------------------------------------------------
# 5. SAVE MODEL BUNDLE
# ---------------------------------------------------------------------------
def save_model(model, scaler, feature_columns, num_cols, label_encoders, target_le, path=MODEL_PATH):
    bundle = {
        "model": model,
        "scaler": scaler,
        "feature_columns": feature_columns,
        "num_cols": num_cols,
        "label_encoders": label_encoders,
        "target_encoder": target_le,
    }
    with open(path, "wb") as f:
        pickle.dump(bundle, f)
    print(f"\nSaved model bundle to {path}")


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    df = load_data()
    run_eda(df)
    df_processed, label_encoders, target_le = preprocess(df)
    best_model, best_name, scaler, feature_columns, num_cols = train_and_evaluate(df_processed)
    save_model(best_model, scaler, feature_columns, num_cols, label_encoders, target_le)
    print("\nDone. You can now run the Flask app: python app.py")