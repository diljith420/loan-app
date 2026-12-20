# ==============================================================================
# 1. IMPORTS
# ==============================================================================
from pathlib import Path                        # builds cross-platform file paths safely

import joblib                                   # loads saved scikit-learn models and feature lists
import matplotlib.pyplot as plt                 # draws the 2x2 confusion matrix heatmap
import numpy as np                                # numerical arrays, histograms, and math helpers
import pandas as pd                               # dataframes for inputs, tables, and CSV exports
import shap                                     # computes tree feature-contribution explanations
import streamlit as st                          # renders the interactive web UI

# ==============================================================================
# 2. PAGE CONFIG & MODEL FILES
# ==============================================================================
st.set_page_config(page_title="SBA Loan Default Predictor", layout="wide")

# Resolve the folder containing this script so relative paths still work on Streamlit Cloud
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "rf_loan_model.joblib"
FEATURES_PATH = BASE_DIR / "loan_features.joblib"

# Stop early with a clear message if the required artifacts are missing
if not MODEL_PATH.exists() or not FEATURES_PATH.exists():
    st.error("Missing rf_loan_model.joblib or loan_features.joblib in the app folder.")
    st.stop()


@st.cache_resource
def load_artifacts():
    # Cache once per server lifecycle so predictions stay fast across reruns
    return joblib.load(MODEL_PATH), joblib.load(FEATURES_PATH)


model, feature_cols = load_artifacts()

# ==============================================================================
# 3. SIDEBAR - RISK CUTOFF
# ==============================================================================
with st.sidebar:
    st.header("Risk Settings")
    # Convert slider % into a probability cutoff (e.g., 50% -> 0.50)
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
# 4. HEADER & SINGLE-LOAN FORM
# ==============================================================================
st.title("🏦 SBA Loan Default Predictor")
st.write("Enter loan details below to estimate default risk or upload a CSV for batch scoring.")

st.subheader("Single Loan Prediction")

# Group inputs inside a form so Streamlit only predicts when the button is clicked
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
    # Map form inputs to the exact column names expected during training
    raw_input = {
        "Term": term,
        "Bank_freq": bank_freq,
        "UrbanRural": urban_rural,
        "SBA_Appv": sba_appv,
        "FranchiseCode": franchise_code,
    }

    # Fill any training columns not exposed in the form with 0.0 and preserve column order
    input_row = {col: raw_input.get(col, 0.0) for col in feature_cols}
    X_single = pd.DataFrame([input_row])[feature_cols]

    # Probability of class 1 (default/charge-off), then apply the sidebar cutoff
    pred_proba = float(model.predict_proba(X_single)[0][1])
    pred_class = int(pred_proba >= threshold)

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

    # --------------------------------------------------------------------------
    # CHART 1: Probability vs cutoff
    # --------------------------------------------------------------------------
    st.subheader("Risk Level")
    m1, m2, m3 = st.columns(3)
    m1.metric("Default Probability", f"{pred_proba * 100:.2f}%")
    m2.metric("Cutoff", f"{threshold_pct}%")
    m3.metric("Decision", "High Risk" if pred_class == 1 else "Low Risk")
    st.progress(min(max(pred_proba, 0.0), 1.0))

    prob_chart_df = pd.DataFrame(
        {"Percent": [pred_proba * 100, threshold_pct]},
        index=["Default Probability", "Cutoff"],
    )
    st.bar_chart(prob_chart_df)

    # ==========================================================================
    # 5. SHAP EXPLANATION
    # ==========================================================================
    st.subheader("Why This Prediction Happened (SHAP)")

    try:
        # Unwrap a scikit-learn Pipeline so TreeExplainer receives the underlying tree model
        if hasattr(model, "steps"):
            X_for_shap = X_single.copy()
            for _, step in model.steps[:-1]:
                if step is not None and step != "passthrough" and hasattr(step, "transform"):
                    X_for_shap = step.transform(X_for_shap)
            tree_model = model.steps[-1][1]
        else:
            X_for_shap = X_single.copy()
            tree_model = model

        # Resolve feature names after any preprocessing steps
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

        # Convert sparse matrices or DataFrames into a dense 2D NumPy array for SHAP
        if hasattr(X_for_shap, "toarray"):
            X_shap_2d = X_for_shap.toarray()
        elif hasattr(X_for_shap, "values"):
            X_shap_2d = X_for_shap.values
        else:
            X_shap_2d = np.asarray(X_for_shap)

        row_input_vals = X_shap_2d[0]

        explainer = shap.TreeExplainer(tree_model)
        shap_values = explainer.shap_values(X_shap_2d)

        # Handle SHAP's different return shapes across versions (list, 3D array, or 2D array)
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

        # Rank features by absolute impact so the biggest drivers appear at the top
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

        # ----------------------------------------------------------------------
        # CHART 2: SHAP bar chart
        # ----------------------------------------------------------------------
        st.caption("Bars above zero increase default risk. Bars below zero lower it.")
        st.bar_chart(shap_df.set_index("Feature")["SHAP Impact (Class 1)"])
    except Exception as exc:
        # Don't take down the prediction UI if SHAP hits a version/model mismatch
        st.warning(f"SHAP explanation skipped: {exc}")

# ==============================================================================
# 6. MODEL COMPARISON & CONFUSION MATRICES (NOTEBOOK TEST SET)
# ==============================================================================
st.divider()
st.subheader("Model Comparison & Confusion Matrices")
st.write(
    "Evaluated on 179,434 held-out loans (147,922 Paid / 0, 31,512 Default / 1). "
    "Random Forest was selected because it catches far more defaults (higher recall)."
)

# Precomputed test-set matrices from bank_loan.ipynb so Cloud doesn't retrain on load
confusion_data = {
    "LogisticRegression": np.array([[143475, 4447], [16998, 14514]]),
    "RandomForest": np.array([[129775, 18147], [5363, 26149]]),
}

comparison_rows = []
for name, cm in confusion_data.items():
    # Unpack 2x2 matrix into True Negatives, False Positives, False Negatives, True Positives
    tn, fp, fn, tp = cm.ravel()
    if name == "LogisticRegression":
        acc, prec, rec, f1 = 0.8805, 0.7654, 0.4606, 0.5751
    else:
        acc, prec, rec, f1 = 0.8690, 0.5903, 0.8298, 0.6899

    comparison_rows.append({
        "Model": name,
        "Accuracy": acc,
        "Default Precision": prec,
        "Default Recall": rec,
        "Default F1": f1,
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    })

comparison_df = pd.DataFrame(comparison_rows)
st.dataframe(comparison_df, use_container_width=True, hide_index=True)

# Let the user switch between models for the detailed confusion matrix view
selected_model_cm = st.selectbox(
    "Inspect Confusion Matrix",
    options=list(confusion_data.keys()),
    index=1,
)
cm = confusion_data[selected_model_cm]

c_left, c_right = st.columns([1, 1.2])
with c_left:
    cm_df = pd.DataFrame(
        cm,
        index=["Actual Paid (0)", "Actual Default (1)"],
        columns=["Pred Paid (0)", "Pred Default (1)"],
    )
    st.dataframe(cm_df, use_container_width=True)

with c_right:
    # Draw heatmap and explicitly close the figure to avoid memory leaks across reruns
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred Paid (0)", "Pred Default (1)"])
    ax.set_yticklabels(["Actual Paid (0)", "Actual Default (1)"])
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color=color, fontsize=10)
    ax.set_title(f"{selected_model_cm} Confusion Matrix")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

st.caption(
    "Recall matters most here: missing a default (FN) costs more than flagging a paid loan (FP). "
    "Note: Confusion matrix counts above are approximated from your notebook's reported precision/recall."
)

# ==============================================================================
# 7. BATCH PREDICTION (CSV UPLOAD)
# ==============================================================================
st.divider()
st.subheader("Batch Prediction (CSV Upload)")
uploaded_file = st.file_uploader("Upload a loan CSV file", type=["csv"])

if uploaded_file is not None:
    batch_df = pd.read_csv(uploaded_file)

    # Validate schema and non-empty rows before scoring
    missing_cols = [col for col in feature_cols if col not in batch_df.columns]
    if missing_cols:
        st.error(f"Missing required columns: {missing_cols}")
    elif batch_df.empty:
        st.warning("Uploaded CSV has no rows.")
    else:
        X_batch = batch_df[feature_cols]
        probs = model.predict_proba(X_batch)[:, 1]
        batch_df["default_probability"] = probs.round(4)
        batch_df["predicted_default"] = (probs >= threshold).astype(int)

        total = len(batch_df)
        high = int(batch_df["predicted_default"].sum())
        s1, s2, s3 = st.columns(3)
        s1.metric("Total Loans", total)
        s2.metric("High Risk", high)
        s3.metric("High Risk %", f"{high / total * 100:.1f}%")

        st.dataframe(batch_df.head(20), use_container_width=True)

        # ----------------------------------------------------------------------
        # CHART 3: High vs Low risk count
        # ----------------------------------------------------------------------
        c1, c2 = st.columns(2)
        with c1:
            st.write("**High vs Low Risk Loans**")
            risk_counts = pd.Series({"Low Risk": total - high, "High Risk": high})
            st.bar_chart(risk_counts)

        # ----------------------------------------------------------------------
        # CHART 4: Histogram of default probabilities
        # ----------------------------------------------------------------------
        with c2:
            st.write("**Distribution of Default Probabilities**")
            counts, edges = np.histogram(probs, bins=10, range=(0, 1))
            labels = [f"{int(edges[i] * 100)}-{int(edges[i + 1] * 100)}%" for i in range(10)]
            st.bar_chart(pd.Series(counts, index=labels))

        st.download_button(
            label="Download Predictions CSV",
            data=batch_df.to_csv(index=False).encode("utf-8"),
            file_name="loan_predictions.csv",
            mime="text/csv",
        )
