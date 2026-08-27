# 🏦 Loan Approval Prediction System

A production-ready, full-stack Machine Learning web application that predicts loan
approval eligibility. Built with a **FastAPI** backend serving a scikit-learn model,
and a **Streamlit** dashboard frontend styled as a modern fintech product.

> Converted from the original `Loan_Approval_Prediction.ipynb` notebook, which
> compared 9 classification algorithms (Logistic Regression, Naive Bayes, KNN,
> Decision Tree, SVC, Random Forest, Gradient Boosting, AdaBoost, XGBoost) and
> selected **AdaBoost** as the best model by ROC-AUC.

---

## ⚠️ Important note about the model artifacts

The original notebook trains on `loan_approval_data.csv`, which was **not**
included with the notebook supplied for this conversion. So that the app runs
end-to-end out of the box, `notebooks/train_model.py` generates a **synthetic
dataset** that mirrors the notebook's exact schema (same columns, same ~5%
missing-value rate, same category values) and trains the identical
preprocessing + AdaBoost pipeline on it to produce `backend/model.pkl` and
`backend/preprocessor.pkl`.

**To use your real, original model:**
1. Drop your real `loan_approval_data.csv` into `notebooks/`.
2. Open `notebooks/train_model.py` and set `USE_REAL_CSV = True`.
3. Run `python notebooks/train_model.py` — it will overwrite
   `backend/model.pkl` / `backend/preprocessor.pkl` with artifacts trained on
   your real data, using the exact pipeline from the notebook.

---

## 📁 Project Structure

```
Loan-Approval-System/
│
├── backend/
│   ├── app.py              # FastAPI app (/, /health, /predict, /model-info)
│   ├── predict.py          # Model loading + inference logic
│   ├── schemas.py          # Pydantic request/response models
│   ├── model.pkl           # Trained AdaBoost classifier
│   ├── preprocessor.pkl    # Fitted ColumnTransformer (impute/scale/encode)
│   ├── metadata.pkl        # Model metrics + category values
│   └── requirements.txt
│
├── frontend/
│   ├── app.py               # Streamlit dashboard UI
│   ├── utils.py              # API client, PDF report generator
│   ├── assets/
│   │   ├── logo.png
│   │   └── background.png
│   └── requirements.txt
│
├── notebooks/
│   ├── Loan_Approval_Prediction.ipynb   # Original EDA + model comparison notebook
│   └── train_model.py                   # Reproducible training script -> pkl artifacts
│
├── screenshots/            # Add UI screenshots here
└── README.md
```

---

## 🚀 Getting Started

### 1. Backend (FastAPI)

```bash
cd backend
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
uvicorn app:app --reload --port 8000
```

The API will be live at `http://localhost:8000`, with interactive docs at
`http://localhost:8000/docs`.

### 2. Frontend (Streamlit)

In a separate terminal:

```bash
cd frontend
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
# point the frontend at your backend (defaults to http://localhost:8000)
export LOAN_API_URL=http://localhost:8000   # Windows: set LOAN_API_URL=http://localhost:8000
streamlit run app.py
```

Open the URL Streamlit prints (usually `http://localhost:8501`).

### 3. (Re)training the model

```bash
cd notebooks
python train_model.py
```

This writes fresh `model.pkl` / `preprocessor.pkl` / `metadata.pkl` into `backend/`.

---

## 🔌 API Reference

| Method | Endpoint      | Description                              |
|--------|---------------|-------------------------------------------|
| GET    | `/`           | API status message                        |
| GET    | `/health`     | Health check — `{status, model_loaded}`  |
| GET    | `/model-info` | Model metadata (accuracy, ROC-AUC, categories) |
| POST   | `/predict`    | Runs a prediction for one applicant       |

**POST /predict** — request body:

```json
{
  "gender": "Male",
  "marital_status": "Married",
  "education_level": "Graduate",
  "applicant_income": 6000,
  "coapplicant_income": 2000,
  "credit_score": 750,
  "dti_ratio": 0.25,
  "savings": 20000,
  "property_area": "Urban",
  "employment_status": "Full-Time",
  "loan_purpose": "Home",
  "employer_category": "Private"
}
```

**Response:**

```json
{
  "prediction": "Approved",
  "probability": 0.87,
  "risk_level": "Low"
}
```

Invalid input returns `422` with a validation error detail. If the model
failed to load, all inference endpoints return `503`.

---

## 🧠 Model Details

The training pipeline (see `notebooks/train_model.py`, mirroring the original
notebook exactly):

- **Numeric features** (`Applicant_Income`, `Coapplicant_Income`,
  `Credit_Score`, `DTI_Ratio`, `Savings`): mean-imputed, then standard-scaled.
- **Categorical features** (`Property_Area`, `Employment_Status`,
  `Loan_Purpose`, `Employer_Category`): most-frequent imputed, then
  one-hot encoded (`drop='first'`).
- **Binary features** (`Gender`, `Marital_Status`, `Education_Level`):
  manually mapped to 0/1 before the split, most-frequent imputed.
- **Classifier**: `AdaBoostClassifier(n_estimators=100)` — the top performer
  in the notebook's 9-model comparison (ROC-AUC 0.98 on the original data).

Fields like `Applicant_ID`, `Age`, `Dependents`, `Existing_Loans`,
`Collateral_Value`, `Loan_Amount`, and `Loan_Term` exist in the raw dataset
but were **not** used by the trained pipeline in the source notebook, so
they are intentionally excluded from the API/UI to stay faithful to the
original model.

---

## 🖥️ Frontend Features

- Modern banking-dashboard theme with custom CSS (rounded cards, shadows,
  gradients, hover states)
- Responsive multi-column input form with dropdowns/sliders for categorical
  and bounded fields
- Animated Approved/Rejected result cards
- Probability gauge chart (Plotly)
- Risk level badge (Low / Medium / High)
- "Why this prediction?" panel with applicant summary + key model drivers
- Downloadable PDF prediction report
- Session-based prediction history table
- Friendly error states for server-offline / timeout / invalid-input cases
- Sidebar with project overview, workflow, tech stack, model info, and
  developer links

---

## ☁️ Deployment

### Backend — Render / Railway

1. Push this repo to GitHub.
2. Create a new **Web Service** on [Render](https://render.com) or
   [Railway](https://railway.app), pointing at the `backend/` directory.
3. Build command: `pip install -r requirements.txt`
4. Start command: `uvicorn app:app --host 0.0.0.0 --port $PORT`
5. Note the deployed URL (e.g. `https://loan-api.onrender.com`).

### Frontend — Streamlit Community Cloud

1. Go to [share.streamlit.io](https://share.streamlit.io) and connect your
   GitHub repo.
2. Set the app's main file to `frontend/app.py`.
3. Under **Advanced settings → Secrets**, add:
   ```
   LOAN_API_URL = "https://loan-api.onrender.com"
   ```
4. Deploy. Streamlit will install from `frontend/requirements.txt` automatically.

---

## 📸 Screenshots

_Add screenshots of the home page, input form, and Approved/Rejected result
cards to `screenshots/` and reference them here._

---

## 🧰 Tech Stack

`Python` · `FastAPI` · `Streamlit` · `scikit-learn` · `Pandas` · `NumPy` ·
`Joblib` · `Plotly` · `ReportLab` · `Pydantic`

---

## 📄 License

This project is provided as-is for portfolio and educational purposes.
