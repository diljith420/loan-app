# 🏦 SBA Loan Default Predictor

A web app that predicts whether an SBA (Small Business Administration) loan is likely to default, using a trained Random Forest model. It explains every prediction with SHAP and supports both single-loan and batch scoring.

**Live app:** https://loan-app-q7gjq6z37eu6be56ga2mhh.streamlit.app/

## Features

- **Single loan prediction:** enter loan details and get the default probability and a High Risk / Low Risk result.
- **Adjustable risk cutoff:** change the threshold (10% to 90%) from the sidebar.
- **SHAP explanations:** a table and bar chart showing which features push the risk up or down.
- **Batch scoring:** upload a CSV, get predictions for every loan, and download the results.
- **Charts:** probability vs cutoff, SHAP impact, High vs Low Risk counts, probability distribution, and prediction history.
- **Prediction log:** each single prediction is saved to `prediction_history.csv`.

## Model Inputs

| Feature | Description |
|---|---|
| `Term` | Loan term in months |
| `Bank_freq` | Bank frequency |
| `UrbanRural` | 0 = Undefined, 1 = Urban, 2 = Rural |
| `SBA_Appv` | SBA approved amount ($) |
| `FranchiseCode` | Franchise code |

For batch prediction, the uploaded CSV must contain these same columns.

## Tech Stack

- Python
- Streamlit (web app)
- scikit-learn (Random Forest model)
- SHAP (model explanations)
- pandas, NumPy, joblib

## Project Structure

```
bank_project/
├── bank_app.py            # Streamlit app
├── rf_loan_model.joblib   # Trained Random Forest model
├── loan_features.joblib   # Feature names and column order
├── bank_loan.ipynb        # Notebook: data analysis and model training
└── requirements.txt       # Python packages
```

## Run Locally

1. Install the packages:
   ```
   pip install -r requirements.txt
   ```
2. Start the app:
   ```
   streamlit run bank_app.py
   ```
3. Open the link shown in the terminal (usually http://localhost:8501).

## Deployment

The app is deployed on Streamlit Community Cloud.

- Python version: 3.12
- Main file path: `bank_project/bank_app.py`
- Packages are installed from `requirements.txt` (scikit-learn is pinned to 1.6.1 to match the trained model)

## Notes

- On the hosted version, `prediction_history.csv` may reset when the server restarts.
- Predictions are an estimate based on historical data and should not be the only basis for a lending decision.

## Author

Diljith R
