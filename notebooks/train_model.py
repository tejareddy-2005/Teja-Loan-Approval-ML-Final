"""
train_model.py
================
Reproduces the preprocessing + modeling pipeline from
`Loan_Approval_Prediction.ipynb` and exports production artifacts
(`preprocessor.pkl`, `model.pkl`) consumed by the FastAPI backend.

IMPORTANT
---------
The original notebook trains on `loan_approval_data.csv`, which was NOT
included with the notebook that was supplied for this conversion. To keep
the generated application fully runnable end-to-end, this script builds a
synthetic dataset that mirrors the exact schema, category values, and
approximate feature/target relationships described in the notebook
(1000 rows, ~5% missing values per column, Credit_Score as the strongest
driver of approval, etc).

>>> REPLACE THIS STEP WITH YOUR REAL DATA <<<
To use your real model:
1. Put your original `loan_approval_data.csv` in this `notebooks/` folder.
2. Set `USE_REAL_CSV = True` below.
3. Re-run this script: `python train_model.py`
   It will use the exact same ColumnTransformer + AdaBoostClassifier
   pipeline that scored highest (ROC-AUC 0.98) in the notebook's model
   comparison, and overwrite backend/preprocessor.pkl and backend/model.pkl.
"""

import os
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score

# --------------------------------------------------------------------------
# CONFIG
# --------------------------------------------------------------------------
USE_REAL_CSV = True          # flip to True once you drop in the real CSV
REAL_CSV_PATH = "loan_approval_data.csv"
RANDOM_STATE = 42
N_SYNTHETIC_ROWS = 1000
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "backend")

CATEGORY_VALUES = {
    "Property_Area": ["Urban", "Semiurban", "Rural"],
    "Employment_Status": ["Full-Time", "Part-Time", "Self-Employed", "Unemployed"],
    "Loan_Purpose": ["Home", "Education", "Business", "Personal", "Car"],
    "Employer_Category": ["Private", "Government", "MNC", "Startup"],
}


def make_synthetic_dataset(n=N_SYNTHETIC_ROWS, seed=RANDOM_STATE) -> pd.DataFrame:
    """Builds a synthetic dataset matching the notebook's schema."""
    rng = np.random.default_rng(seed)

    gender = rng.choice(["Male", "Female"], size=n, p=[0.6, 0.4])
    marital = rng.choice(["Married", "Single"], size=n, p=[0.6, 0.4])
    education = rng.choice(["Graduate", "Not Graduate"], size=n, p=[0.75, 0.25])
    applicant_income = rng.normal(6000, 2500, n).clip(1200, 25000).round(2)
    coapplicant_income = rng.normal(1800, 1500, n).clip(0, 15000).round(2)
    credit_score = rng.normal(650, 90, n).clip(300, 850).round(0)
    dti_ratio = rng.normal(0.35, 0.12, n).clip(0.02, 0.9).round(3)
    savings = rng.normal(12000, 8000, n).clip(0, 80000).round(2)
    property_area = rng.choice(CATEGORY_VALUES["Property_Area"], size=n)
    employment_status = rng.choice(CATEGORY_VALUES["Employment_Status"], size=n, p=[0.55, 0.15, 0.2, 0.1])
    loan_purpose = rng.choice(CATEGORY_VALUES["Loan_Purpose"], size=n)
    employer_category = rng.choice(CATEGORY_VALUES["Employer_Category"], size=n)

    # Approval driven mainly by Credit_Score (~0.47 corr per the notebook's
    # EDA), with income and DTI as secondary factors, plus noise.
    score = (
        0.006 * (credit_score - 600)
        + 0.00008 * (applicant_income + coapplicant_income - 6000)
        - 2.2 * (dti_ratio - 0.35)
        + 0.00003 * (savings - 12000)
        + rng.normal(0, 0.6, n)
    )
    prob_approved = 1 / (1 + np.exp(-score))
    loan_approved = np.where(prob_approved > 0.5, "Yes", "No")

    df = pd.DataFrame({
        "Applicant_ID": np.arange(1, n + 1),
        "Applicant_Income": applicant_income,
        "Coapplicant_Income": coapplicant_income,
        "Employment_Status": employment_status,
        "Age": rng.integers(21, 65, n),
        "Marital_Status": marital,
        "Dependents": rng.integers(0, 4, n),
        "Credit_Score": credit_score,
        "Existing_Loans": rng.integers(0, 3, n),
        "DTI_Ratio": dti_ratio,
        "Savings": savings,
        "Collateral_Value": rng.normal(20000, 15000, n).clip(0, 100000).round(2),
        "Loan_Amount": rng.normal(15000, 8000, n).clip(1000, 60000).round(2),
        "Loan_Term": rng.choice([12, 24, 36, 60, 120, 180, 360], size=n),
        "Loan_Purpose": loan_purpose,
        "Property_Area": property_area,
        "Education_Level": education,
        "Gender": gender,
        "Employer_Category": employer_category,
        "Loan_Approved": loan_approved,
    })

    # Sprinkle ~5% missing values per column, like the original data.
    for col in df.columns:
        if col in ("Applicant_ID", "Loan_Approved"):
            continue
        mask = rng.random(n) < 0.045
        df.loc[mask, col] = np.nan

    return df


def load_dataset() -> pd.DataFrame:
    if USE_REAL_CSV:
        path = os.path.join(os.path.dirname(__file__), REAL_CSV_PATH)
        print(f"Loading real dataset from {path}")
        return pd.read_csv(path)
    print("USE_REAL_CSV is False -> generating a synthetic dataset that "
          "mirrors the notebook's schema. See the module docstring to plug "
          "in your real CSV.")
    return make_synthetic_dataset()


def main():
    df = load_dataset()

    df.dropna(subset=["Applicant_ID", "Loan_Approved"], inplace=True)

    df["Loan_Approved"] = df["Loan_Approved"].map({"Yes": 1, "No": 0})
    df["Gender"] = df["Gender"].map({"Female": 0, "Male": 1})
    df["Marital_Status"] = df["Marital_Status"].map({"Single": 0, "Married": 1})
    df["Education_Level"] = df["Education_Level"].map({"Not Graduate": 0, "Graduate": 1})

    num_cols = ["Applicant_Income", "Coapplicant_Income", "Credit_Score", "DTI_Ratio", "Savings"]
    ohe_cols = ["Property_Area", "Employment_Status", "Loan_Purpose", "Employer_Category"]
    binary_cols = ["Gender", "Marital_Status", "Education_Level"]

    X = df.drop("Loan_Approved", axis=1)
    y = df["Loan_Approved"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=RANDOM_STATE, stratify=y
    )

    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler()),
    ])
    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(drop="first", handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("num", num_pipeline, num_cols),
        ("cat", cat_pipeline, ohe_cols),
        ("bin", SimpleImputer(strategy="most_frequent"), binary_cols),
    ])

    # AdaBoost was the notebook's top model by ROC-AUC (0.98).
    classifier = AdaBoostClassifier(n_estimators=100, random_state=RANDOM_STATE)

    X_train_t = preprocessor.fit_transform(X_train, y_train)
    X_test_t = preprocessor.transform(X_test)

    classifier.fit(X_train_t, y_train)
    y_pred = classifier.predict(X_test_t)
    y_prob = classifier.predict_proba(X_test_t)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    print(f"Test Accuracy : {acc:.3f}")
    print(f"Test ROC-AUC  : {auc:.3f}")
    print(classification_report(y_test, y_pred))

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    joblib.dump(preprocessor, os.path.join(OUTPUT_DIR, "preprocessor.pkl"))
    joblib.dump(classifier, os.path.join(OUTPUT_DIR, "model.pkl"))

    metadata = {
        "model_name": "AdaBoostClassifier",
        "test_accuracy": round(float(acc), 4),
        "test_roc_auc": round(float(auc), 4),
        "num_cols": num_cols,
        "ohe_cols": ohe_cols,
        "binary_cols": binary_cols,
        "category_values": CATEGORY_VALUES,
        "trained_on": "synthetic" if not USE_REAL_CSV else "real_csv",
    }
    joblib.dump(metadata, os.path.join(OUTPUT_DIR, "metadata.pkl"))
    print(f"\nSaved preprocessor.pkl, model.pkl, metadata.pkl -> {os.path.abspath(OUTPUT_DIR)}")


if __name__ == "__main__":
    main()
