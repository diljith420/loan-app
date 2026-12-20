# 🏦 SBA Loan Default Predictor

An interactive machine learning web application built with Streamlit that predicts the probability of default (charge-off) on Small Business Administration (SBA) loans. It supports both single-loan risk scoring with SHAP explanations and batch CSV scoring.

🔗 Live App: https://loan-app-u9p3maj8nqjmtkkvsubmhj.streamlit.app/
👤 Author: Diljith

## ✨ Features

- Single Loan Prediction: Enter loan details (Term, SBA_Appv, UrbanRural, Bank_freq, FranchiseCode) to get an instant default probability and risk classification.
- Adjustable Risk Cutoff: Use the sidebar slider (10%–90%, default 50%) to tune the threshold for flagging High Risk loans.
- SHAP Explanations: View per-feature contributions showing which inputs push default risk up or down for an individual prediction.
- Model Comparison & Confusion Matrices: Compare Logistic Regression vs. Random Forest on the held-out test set with metrics (Accuracy, Precision, Recall, F1) and an interactive 2×2 confusion matrix view.
- Batch Prediction (CSV Upload): Upload a CSV file to score multiple loans at once, inspect risk distributions, and download the scored results as a CSV.

## 📊 Model Summary

Two models were trained and evaluated on 179,434 held-out loans (147,922 Paid / 0, 31,512 Default / 1):

| Model | Accuracy | Default Precision | Default Recall | Default F1 |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.8805 | 0.7654 | 0.4606 | 0.5751 |
| Random Forest (selected) | 0.8690 | 0.5903 | 0.8298 | 0.6899 |

Why Random Forest?
Missing a loan that defaults (false negative) is more costly for a lender than flagging a good loan for review (false positive). Random Forest with class_weight="balanced" was chosen because it achieves 82.98% recall on defaults.

### Top Features Driving Predictions
- Term (loan duration in months)
- FranchiseCode
- Bank_freq
- UrbanRural
- SBA_Appv (SBA-approved amount)

## 📁 Project Structure

loan-app/
├── bank_project/
│   ├── bank_app.py              # Main Streamlit application
│   ├── rf_loan_model.joblib     # Trained Random Forest model
│   └── loan_features.joblib     # Feature column list used by the model
├── bank_loan.ipynb              # Data cleaning, EDA, modeling & evaluation notebook
├── requirements.txt             # Python dependencies
└── README.md                    # Project documentation

## 🚀 Run Locally

1. Clone the repository
   git clone https://github.com/<your-username>/loan-app.git
   cd loan-app

2. Install dependencies
   pip install -r requirements.txt

3. Run the Streamlit app
   streamlit run bank_project/bank_app.py

## 🛠️ Tech Stack

- Python
- Streamlit (web UI & deployment)
- scikit-learn (Random Forest, Logistic Regression, evaluation)
- SHAP (explainability)
- Pandas & NumPy (data handling)
- Matplotlib (confusion matrix visualization)
- Joblib (model serialization)

## 👤 Author

Diljith
