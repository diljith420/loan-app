# ==============================================================================
# 1. IMPORTS & LIBRARIES
# ==============================================================================
from datetime import datetime  # Timestamps each single-loan check in prediction_history.csv
from pathlib import Path       # Safely checks whether model and CSV files exist

import joblib                  # Loads the pre-trained Random Forest model/pipeline & feature list
import numpy as np               # Handles array shapes cleanly across SHAP versions
import pandas as pd            # Builds single-row and batch DataFrames for model inference
import shap                    # Computes Shapley values to explain each prediction
import streamlit as st         # Renders the interactive web UI in pure Python

# ==============================================================================
# 2. PAGE CONFIG & MODEL ARTIFACTS
# ==============================================================================
# Configures the browser tab title and wide layout (must be called first)
st.set_page_config(page_title="SBA Loan Default Predictor", layout="wide")

MODEL_PATH = Path("rf_loan_model.joblib")       # Trained Random Forest model or Pipeline ("the brain")
FEATURES_PATH = Path("loan_features.joblib")    # Exact feature names & column order ("the checklist")
HISTORY_PATH = Path("prediction_history.csv")   # Audit log CSV recording single-loan predictions

# Stops the app early with a clear error if either required .joblib artifact is missing
if not MODEL_PATH.exists() or not FEATURES_PATH.exists():
    st.error("Missing rf_loan_model.joblib or loan_features.joblib in the app folder.")
    st.stop()


# Caches the loaded artifacts in memory so Streamlit doesn't reload them on every rerun
@st.cache_resource
def load_artifacts():
    return joblib.load(MODEL_PATH), joblib.load(FEATURES_PATH)


model, feature_cols = load_artifacts()

# ==============================================================================
# 3. SIDEBAR — DEFAULT RISK CUTOFF SLIDER
# ==============================================================================
with st.sidebar:
    st.header("Risk Settings")

    # Controls strictness: lower cutoff = flags more loans as High Risk; higher = fewer
    threshold_pct = st.slider(
        "Default Risk Cutoff (%)",
        min_value=10,
        max_value=90,
        value=50,
        step=5,
        help="Loans with default probability at or above this percentage are marked High Risk (1).",
    )
    threshold = threshold_pct / 100.0  # Converts e.g. 50 (%) into 0.50 for probability comparison

# ==============================================================================
# 4. HEADER & SINGLE-LOAN PREDICTION FORM
# ==============================================================================
st.title("🏦SBA Loan Default Predictor")
st.write("Enter loan details below to estimate default risk or upload a CSV for batch scoring.")

st.subheader("Single Loan Prediction")

# st.form batches inputs so predictions run only when the submit button is clicked
with st.form("single_loan_form"):
    col1, col2 = st.columns(2)

    with col1:
        term = st.number_input("Loan Term (Months)", min_value=0, max_value=600, value=84, step=1)
        sba_appv = st.number_input("SBA Approved Amount ($)", min_value=0.0, value=101000.0, step=1000.0)
        # Maps human-readable labels to numeric codes (0, 1, 2) expected by the model
        urban_rural = st.selectbox(
            "Urban / Rural Code",
            options=[0, 1, 2],
            format_func=lambda x: {0: "0 - Undefined / Unknown", 1: "1 - Urban", 2: "2 - Rural"}[x],
            index=0,
        )

    with col2:
        bank_freq = st.number_input("Bank Frequency", min_value=0.0, value=10.0, step=1.0)
        franchise_code = st.number_input("Franchise Code", min_value=0, value=0, step=1)
        st.write("")
        submitted = st.form_submit_button("Predict Default Risk", use_container_width=True)

# Runs only after the user clicks "Predict Default Risk"
if submitted:
    # 1) Map form variables to the exact feature names used during training
    raw_input = {
        "Term": term,
        "Bank_freq": bank_freq,
        "UrbanRural": urban_rural,
        "SBA_Appv": sba_appv,
        "FranchiseCode": franchise_code,
    }

    # 2) Align columns strictly to loan_features.joblib (defaults any extra column to 0.0)
    input_row = {col: raw_input.get(col, 0.0) for col in feature_cols}
    X_single = pd.DataFrame([input_row])[feature_cols]

    # 3) Predict probability of Default (class 1) and apply the sidebar threshold cutoff
    pred_proba = float(model.predict_proba(X_single)[0][1])
    pred_class = int(pred_proba >= threshold)

    # 4) Show High Risk (1) vs. Low Risk (0) along with the exact probability
    if pred_class == 1:
        st.error(
            f"High Risk / Default (1) — Default Probability: {pred_proba * 100:.2f}% "
            f"(Cutoff: {threshold_pct}%)"
        )
    else:
        st.success(
            f"Low Risk / No Default (0) — Default Probability: {pred_proba * 100:.2f}% "
            f"(Cutoff: {threshold_pct}%)"
        )

    # ==========================================================================
    # 5. SHAP EXPLANATION TABLE (UNWRAPS PIPELINE FOR TREEEXPLAINER)
    # ==========================================================================
    st.subheader("Why This Prediction Happened (SHAP)")

    # If `model` is a scikit-learn Pipeline, run preprocessing steps first and extract the final tree model
    if hasattr(model, "steps"):
        X_for_shap = X_single.copy()
        for _, step in model.steps[:-1]:
            if step is not None and step != "passthrough" and hasattr(step, "transform"):
                X_for_shap = step.transform(X_for_shap)
        tree_model = model.steps[-1][1]
    else:
        X_for_shap = X_single.copy()
        tree_model = model

    # Resolve feature names after any preprocessing transformation
    if hasattr(X_for_shap, "columns"):
        shap_feature_names = list(X_for_shap.columns)
    elif hasattr(model, "get_feature_names_out"):
        try:
            shap_feature_names = list(model.get_feature_names_out())
        except Exception:
            shap_feature_names = [f"feature_{i}" for i in range(X_for_shap.shape[1])]
    else:
        shap_feature_names = (
            list(feature_cols)
            if X_for_shap.shape[1] == len(feature_cols)
            else [f"feature_{i}" for i in range(X_for_shap.shape[1])]
        )

    X_shap_2d = X_for_shap.values if hasattr(X_for_shap, "values") else np.asarray(X_for_shap)
    row_input_vals = X_shap_2d[0]

    # Pass the underlying tree estimator (not the Pipeline wrapper) into TreeExplainer
    explainer = shap.TreeExplainer(tree_model)
    shap_values = explainer.shap_values(X_shap_2d)

    # Extract Class 1 (Default) SHAP values and baseline expected value across SHAP versions
    if isinstance(shap_values, list):
        row_shap = np.asarray(shap_values[1][0], dtype=float)
        exp_val = explainer.expected_value
        base_val = float(np.ravel(exp_val)[1]) if np.size(exp_val) > 1 else float(np.ravel(exp_val)[0])
    elif getattr(shap_values, "ndim", 0) == 3:
        row_shap = np.asarray(shap_values[0, :, 1], dtype=float)
        exp_val = explainer.expected_value
        base_val = float(np.ravel(exp_val)[1]) if np.size(exp_val) > 1 else float(np.ravel(exp_val)[0])
    else:
        row_shap = np.asarray(shap_values[0], dtype=float)
        base_val = float(np.ravel(explainer.expected_value)[0])

    # Table ranking features by how strongly they push this prediction up or down
    shap_df = pd.DataFrame(
        {
            "Feature": shap_feature_names,
            "Input Value": row_input_vals,
            "SHAP Impact (Class 1)": row_shap,
            "Direction": ["Increases Risk" if v > 0 else "Lowers Risk" for v in row_shap],
        }
    )
    shap_df["Abs Impact"] = shap_df["SHAP Impact (Class 1)"].abs()
    shap_df = shap_df.sort_values("Abs Impact", ascending=False).drop(columns=["Abs Impact"])

    st.caption(f"Base Value (Class 1): {base_val:.3f}")
    st.dataframe(shap_df, use_container_width=True)

    # ==========================================================================
    # 6. SAVE SINGLE PREDICTION TO HISTORY CSV
    # ==========================================================================
    # Appends each single-loan check to prediction_history.csv for tracking
    log_entry = pd.DataFrame(
        [
            {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "Term": term,
                "Bank_freq": bank_freq,
                "UrbanRural": urban_rural,
                "SBA_Appv": sba_appv,
                "FranchiseCode": franchise_code,
                "threshold": threshold,
                "predicted_default": pred_class,
                "default_probability": round(pred_proba, 4),
            }
        ]
    )

    write_header = not HISTORY_PATH.exists()
    log_entry.to_csv(HISTORY_PATH, mode="a", header=write_header, index=False)
    st.caption(f"Saved this prediction to {HISTORY_PATH.name}.")

# ==============================================================================
# 7. BATCH PREDICTION (CSV UPLOAD)
# ==============================================================================
st.divider()
st.subheader("Batch Prediction (CSV Upload)")
uploaded_file = st.file_uploader("Upload a loan CSV file", type=["csv"])

if uploaded_file is not None:
    batch_df = pd.read_csv(uploaded_file)

    # Verifies that the uploaded CSV contains every feature required by loan_features.joblib
    missing_cols = [col for col in feature_cols if col not in batch_df.columns]
    if missing_cols:
        st.error(f"Missing required columns: {missing_cols}")
    else:
        # Aligns columns in exact training order and applies the sidebar threshold cutoff
        X_batch = batch_df[feature_cols]
        probs = model.predict_proba(X_batch)[:, 1]
        batch_df["default_probability"] = probs.round(4)
        batch_df["predicted_default"] = (probs >= threshold).astype(int)

        st.dataframe(batch_df.head(20), use_container_width=True)

        # Exports scored batch rows as a downloadable CSV
        st.download_button(
            label="Download Predictions CSV",
            data=batch_df.to_csv(index=False).encode("utf-8"),
            file_name="loan_predictions.csv",
            mime="text/csv",
        )
