# 🏦 SBA Loan Default Predictor
## 🚀 Live Demo
**[Open SBA Loan Default Predictor →](https://loan-app-u9p3maj8nqjmtkkvsubmhj.streamlit.app/)**
 

An interactive Streamlit web application that estimates Small Business Administration (SBA) loan default risk using a Random Forest classifier trained on the SBA National dataset (899,164 raw records)[cite: 3, 4].

## Features

- **Single Loan Prediction:** Enter key loan details (`Term`, `SBA_Appv`, `UrbanRural`, `Bank_freq`, `FranchiseCode`) and adjust the **Default Risk Cutoff (%)** slider (`10%`–`90%`, default `50%`) in the sidebar to classify loans as Low Risk (`0`) or High Risk (`1`)[cite: 4].
- **SHAP Explanations:** Uses `shap.TreeExplainer` to show which features increase or lower the predicted default probability for each single-loan request[cite: 4].
- **Model Comparison & Confusion Matrices:** Compares Logistic Regression and Random Forest on the 179,434 held-out test loans with an interactive confusion matrix heatmap[cite: 3, 4].
- **Batch Prediction (CSV Upload):** Upload a CSV containing the required model feature columns to score multiple loans at once, view risk-distribution charts, and download `loan_predictions.csv`[cite: 4].

## Model Performance

Evaluated on a stratified 80/20 split (179,434 test loans: 147,922 Paid / `0`, 31,512 Default / `1`)[cite: 3, 4]:

| Model | Accuracy | Default Precision | Default Recall | Default F1 |
| :--- | :---: | :---: | :---: | :---: |
| **LogisticRegression** | 0.8805 | 0.7654 | 0.4606 | 0.5751 |
| **RandomForest** *(selected)* | 0.8690 | 0.5903 | 0.8298 | 0.6899 |

`RandomForest` (`n_estimators=100`, `class_weight="balanced"`, `max_depth=12`, `min_samples_leaf=10`) was chosen because it catches far more defaults (82.98% recall vs. 46.06%)[cite: 3, 4].

## Top Predictive Features

From the Random Forest feature importances[cite: 3]:

1. `Term` (0.4372)
2. `FranchiseCode` (0.0607)
3. `Bank_freq` (0.0576)
4. `UrbanRural` (0.0516)
5. `SBA_Appv` (0.0448)
6. `RetainedJob` (0.0432)
7. `GrAppv` (0.0298)
8. `DisbursementGross` (0.0249)
9. `NAICS` (0.0232)
10. `ApprovalFY_2007` (0.0223)

## Project Files

- `bank_app.py` — Main Streamlit application[cite: 4].
- `rf_loan_model.joblib` — Saved Random Forest pipeline artifact[cite: 3, 4].
- `loan_features.joblib` — Saved list of training feature columns expected by `bank_app.py`[cite: 4].
- `lendsense.db` — SQLite database storing the raw SBA table (`sba.loans_raw`)[cite: 3].
- `requirements.txt` — Python dependencies for local execution and Streamlit Community Cloud.

## Run Locally

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
