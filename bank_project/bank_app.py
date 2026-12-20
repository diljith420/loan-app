# ==============================================================================
# 1. IMPORTS & LIBRARIES
# ==============================================================================
from pathlib import Path       # Safely resolves paths relative to this script

import joblib                  # Loads the pre-trained Random Forest model/pipeline & feature list
import numpy as np               # Handles array shapes and batch probability histograms
import pandas as pd            # Builds single-row and batch DataFrames
import shap                    # Computes Shapley values to explain each prediction
import streamlit as st         # Renders the interactive web UI in pure Python

# ==============================================================================
# 2. PAGE CONFIG & MODEL ARTIFACTS
# ==============================================================================
st.set_page_config(page_title="SBA Loan Default Predictor", layout="wide")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "rf_loan_model.joblib"
FEATURES_PATH = BASE_DIR / "loan_features.joblib"

if not MODEL_PATH.exists() or not FEATURES_PATH.exists():
    st.error("Missing rf_loan_model.joblib or loan_features.joblib in the app folder.")
    st.stop()


@st.cache_resource
def load_artifacts():
    return joblib.load(MODEL_PATH), joblib.load(FEATURES_PATH)


model, feature_cols = load_artifacts()

# ==============================================================================
# 3. SIDEBAR — DEFAULT RISK CUTOFF SLIDER
# ==============================================================================
with st.sidebar:
    st.header("Risk Settings")

    threshold_pct = st.slider(
        "Default Risk Cutoff (%)",
        min_value=10,
        max_value=90,
        value=50,
        step=5,
        help="Loans with default probability at or above this percentage are marked High Risk (1).",
    )
    threshold = threshold_pct / 100.0

# ==============================================================================
# 4. HEADER & SINGLE-LOAN PREDICTION FORM
# ==============================================================================
st.title("SBA Loan Default Predictor")
st.write("Enter loan details below to estimate default risk or upload a CSV for batch scoring.")

st.subheader("Single Loan Prediction")

with st.form("single_loan_form"):
    col1, col2 = st.columns(2)

    with col1:
        term = st.number_input("Loan Term (Months)", min_value=0, max_value=600, value=84, step=1)
        sba_appv = st.number_input("SBA Approved Amount ($)", min_value=0.0, value=101000.0, step=1000.0)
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

if submitted:
    raw_input = {
        "Term": term,
        "Bank_freq": bank_freq,
        "UrbanRural": urban_rural,
        "SBA_Appv": sba_appv,
        "FranchiseCode": franchise_code,
    }

    input_row = {col: raw_input.get(col, 0.0) for col in feature_cols}
    X_single = pd.DataFrame([input_row])[feature_cols]

    pred_proba = float(model.predict_proba(X_single)[0][1])
    pred_class = int(pred_proba >= threshold)
    decision_label = "High Risk (1)" if pred_class == 1 else "Low Risk (0)"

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

    # Risk Level section: metrics, progress bar, and probability vs. cutoff comparison
    st.subheader("Risk Level")
    m1, m2, m3 = st.columns(3)
    m1.metric("Default Probability", f"{pred_proba * 100:.2f}%")
    m2.metric("Risk Cutoff", f"{threshold_pct}%")
    m3.metric("Decision", decision_label)

    st.progress(min(max(pred_proba, 0.0), 1.0))

    cutoff_df = pd.DataFrame(
        {"Percentage": [pred_proba * 100.0, float(threshold_pct)]},
        index=["Default Probability", "Cutoff"],
    )
    st.bar_chart(cutoff_df)

    # ==========================================================================
    # 5. SHAP EXPLANATION TABLE & BAR CHART (UNWRAPS PIPELINE)
    # ==========================================================================
    st.subheader("Why This Prediction Happened (SHAP)")

    if hasattr(model, "steps"):
        X_for_shap = X_single.copy()
        for _, step in model.steps[:-1]:
            if step is not None and step != "passthrough" and hasattr(step, "transform"):
                X_for_shap = step.transform(X_for_shap)
        tree_model = model.steps[-1][1]
    else:
        X_for_shap = X_single.copy()
        tree_model = model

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

    explainer = shap.TreeExplainer(tree_model)
    shap_values = explainer.shap_values(X_shap_2d)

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

    st.bar_chart(shap_df.set_index("Feature")["SHAP Impact (Class 1)"])
    st.caption("Positive bars push toward Default (1); negative bars push toward Low Risk (0).")

# ==============================================================================
# 6. BATCH PREDICTION (CSV UPLOAD)
# ==============================================================================
st.divider()
st.subheader("Batch Prediction (CSV Upload)")
uploaded_file = st.file_uploader("Upload a loan CSV file", type=["csv"])

if uploaded_file is not None:
    batch_df = pd.read_csv(uploaded_file)

    missing_cols = [col for col in feature_cols if col not in batch_df.columns]
    if missing_cols:
        st.error(f"Missing required columns: {missing_cols}")
    else:
        X_batch = batch_df[feature_cols]
        probs = model.predict_proba(X_batch)[:, 1]
        preds = (probs >= threshold).astype(int)

        batch_df["default_probability"] = probs.round(4)
        batch_df["predicted_default"] = preds

        total_loans = len(batch_df)
        high_risk_count = int(preds.sum())
        low_risk_count = int(total_loans - high_risk_count)
        high_risk_pct = (high_risk_count / total_loans * 100.0) if total_loans else 0.0

        b1, b2, b3 = st.columns(3)
        b1.metric("Total Loans", total_loans)
        b2.metric("High Risk", high_risk_count)
        b3.metric("High Risk %", f"{high_risk_pct:.2f}%")

        risk_counts_df = pd.DataFrame(
            {"Loans": [high_risk_count, low_risk_count]},
            index=["High Risk (1)", "Low Risk (0)"],
        )
        st.bar_chart(risk_counts_df)

        counts, bin_edges = np.histogram(probs, bins=10, range=(0.0, 1.0))
        bin_labels = [f"{bin_edges[i]:.1f}-{bin_edges[i + 1]:.1f}" for i in range(len(counts))]
        hist_df = pd.DataFrame({"Loans": counts}, index=bin_labels)
        st.bar_chart(hist_df)

        st.dataframe(batch_df.head(20), use_container_width=True)

        st.download_button(
            label="Download Predictions CSV",
            data=batch_df.to_csv(index=False).encode("utf-8"),
            file_name="loan_predictions.csv",
            mime="text/csv",
        )
