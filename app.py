"""
Credit Card Fraud Detection — Streamlit App
Live prediction interface for the trained fraud detection model.
"""

import streamlit as st
import numpy as np
import pandas as pd
import joblib
import os

st.set_page_config(
    page_title="Fraud Detection",
    page_icon="🔍",
    layout="wide"
)

MODEL_PATH = "models/best_model.joblib"
FEATURES_PATH = "models/feature_cols.joblib"


@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None, None
    model = joblib.load(MODEL_PATH)
    features = joblib.load(FEATURES_PATH)
    return model, features


def main():
    st.title("Credit Card Fraud Detection")
    st.markdown("Real-time transaction fraud scoring powered by machine learning.")
    st.markdown("---")

    model, feature_cols = load_model()

    if model is None:
        st.error(
            "Model not found. Run the notebook first to train and save the model."
        )
        return

    st.sidebar.header("About")
    st.sidebar.markdown("""
    This app uses a machine learning model trained on **284,807 credit card transactions** 
    to detect fraud in real-time.
    
    **The challenge:** Only 0.17% of transactions are fraudulent. 
    The model uses SMOTE oversampling and is optimized for recall 
    (catching as many frauds as possible).
    
    **Features V1-V28** are PCA-transformed for privacy. 
    Only Amount is in original form.
    """)

    st.sidebar.markdown("---")
    st.sidebar.markdown("**Model Performance**")
    st.sidebar.markdown("- ROC-AUC: ~0.97+")
    st.sidebar.markdown("- Optimized for high recall")

    tab1, tab2 = st.tabs(["Single Transaction", "Batch Upload"])

    with tab1:
        st.subheader("Analyze a Single Transaction")
        st.markdown("Adjust the sliders to simulate a transaction and get a fraud score.")

        col1, col2, col3 = st.columns(3)

        with col1:
            amount = st.number_input("Transaction Amount ($)", min_value=0.0,
                                     max_value=25000.0, value=150.0, step=10.0)
            time_val = st.slider("Time (seconds from first transaction)",
                                 0, 172800, 50000)
            v1 = st.slider("V1", -5.0, 5.0, 0.0, 0.1)
            v2 = st.slider("V2", -5.0, 5.0, 0.0, 0.1)
            v3 = st.slider("V3", -5.0, 5.0, 0.0, 0.1)
            v4 = st.slider("V4", -5.0, 5.0, 0.0, 0.1)
            v5 = st.slider("V5", -5.0, 5.0, 0.0, 0.1)
            v6 = st.slider("V6", -5.0, 5.0, 0.0, 0.1)
            v7 = st.slider("V7", -5.0, 5.0, 0.0, 0.1)
            v8 = st.slider("V8", -5.0, 5.0, 0.0, 0.1)
            v9 = st.slider("V9", -5.0, 5.0, 0.0, 0.1)
            v10 = st.slider("V10", -5.0, 5.0, 0.0, 0.1)

        with col2:
            v11 = st.slider("V11", -5.0, 5.0, 0.0, 0.1)
            v12 = st.slider("V12", -5.0, 5.0, 0.0, 0.1)
            v13 = st.slider("V13", -5.0, 5.0, 0.0, 0.1)
            v14 = st.slider("V14", -5.0, 5.0, 0.0, 0.1)
            v15 = st.slider("V15", -5.0, 5.0, 0.0, 0.1)
            v16 = st.slider("V16", -5.0, 5.0, 0.0, 0.1)
            v17 = st.slider("V17", -5.0, 5.0, 0.0, 0.1)
            v18 = st.slider("V18", -5.0, 5.0, 0.0, 0.1)
            v19 = st.slider("V19", -5.0, 5.0, 0.0, 0.1)
            v20 = st.slider("V20", -5.0, 5.0, 0.0, 0.1)

        with col3:
            v21 = st.slider("V21", -5.0, 5.0, 0.0, 0.1)
            v22 = st.slider("V22", -5.0, 5.0, 0.0, 0.1)
            v23 = st.slider("V23", -5.0, 5.0, 0.0, 0.1)
            v24 = st.slider("V24", -5.0, 5.0, 0.0, 0.1)
            v25 = st.slider("V25", -5.0, 5.0, 0.0, 0.1)
            v26 = st.slider("V26", -5.0, 5.0, 0.0, 0.1)
            v27 = st.slider("V27", -5.0, 5.0, 0.0, 0.1)
            v28 = st.slider("V28", -5.0, 5.0, 0.0, 0.1)

        if st.button("Analyze Transaction", type="primary", use_container_width=True):
            v_features = [v1, v2, v3, v4, v5, v6, v7, v8, v9, v10,
                          v11, v12, v13, v14, v15, v16, v17, v18, v19, v20,
                          v21, v22, v23, v24, v25, v26, v27, v28]

            from sklearn.preprocessing import StandardScaler
            amount_scaled = (amount - 88.35) / 250.12
            time_scaled = (time_val - 94813.86) / 47488.15

            input_data = np.array(v_features + [amount_scaled, time_scaled]).reshape(1, -1)
            input_df = pd.DataFrame(input_data, columns=feature_cols)

            fraud_prob = model.predict_proba(input_df)[0][1]
            prediction = "FRAUD" if fraud_prob >= 0.5 else "LEGITIMATE"

            st.markdown("---")
            st.subheader("Result")

            col_r1, col_r2, col_r3 = st.columns(3)

            with col_r1:
                if prediction == "FRAUD":
                    st.error(f"**{prediction}**")
                else:
                    st.success(f"**{prediction}**")

            with col_r2:
                st.metric("Fraud Probability", f"{fraud_prob:.2%}")

            with col_r3:
                st.metric("Transaction Amount", f"${amount:.2f}")

            if fraud_prob >= 0.5:
                st.warning(
                    "This transaction has been flagged as potentially fraudulent. "
                    "In a production system, this would trigger a review or block."
                )
            else:
                st.info(
                    "This transaction appears legitimate based on the model's analysis."
                )

            # Risk gauge
            st.markdown("### Risk Level")
            risk_value = float(fraud_prob)
            if risk_value < 0.2:
                st.progress(risk_value, text="Low Risk")
            elif risk_value < 0.5:
                st.progress(risk_value, text="Medium Risk")
            elif risk_value < 0.8:
                st.progress(risk_value, text="High Risk")
            else:
                st.progress(risk_value, text="Critical Risk")

    with tab2:
        st.subheader("Batch Analysis")
        st.markdown("Upload a CSV file with transactions to analyze multiple at once.")

        uploaded_file = st.file_uploader("Upload CSV", type=['csv'])

        if uploaded_file is not None:
            batch_df = pd.read_csv(uploaded_file)
            st.write(f"Loaded {len(batch_df):,} transactions")

            if 'Amount' in batch_df.columns and 'Amount_scaled' not in batch_df.columns:
                batch_df['Amount_scaled'] = (batch_df['Amount'] - 88.35) / 250.12
            if 'Time' in batch_df.columns and 'Time_scaled' not in batch_df.columns:
                batch_df['Time_scaled'] = (batch_df['Time'] - 94813.86) / 47488.15

            required_cols = feature_cols
            missing_cols = [c for c in required_cols if c not in batch_df.columns]

            if missing_cols:
                st.error(f"Missing columns: {missing_cols}")
            else:
                batch_probs = model.predict_proba(batch_df[feature_cols])[:, 1]
                batch_df['fraud_probability'] = batch_probs
                batch_df['prediction'] = ['FRAUD' if p >= 0.5 else 'LEGIT' for p in batch_probs]

                fraud_count = (batch_df['prediction'] == 'FRAUD').sum()
                legit_count = (batch_df['prediction'] == 'LEGIT').sum()

                col1, col2, col3 = st.columns(3)
                col1.metric("Total Transactions", f"{len(batch_df):,}")
                col2.metric("Flagged as Fraud", f"{fraud_count:,}")
                col3.metric("Legitimate", f"{legit_count:,}")

                st.dataframe(
                    batch_df[['fraud_probability', 'prediction']].sort_values(
                        'fraud_probability', ascending=False
                    ),
                    width='stretch'
                )

                csv = batch_df.to_csv(index=False)
                st.download_button(
                    "Download Results", csv, "fraud_results.csv", "text/csv"
                )

    st.markdown("---")
    st.markdown(
        "*Built with Scikit-learn, XGBoost, and Streamlit. "
        "Model trained on the [Kaggle Credit Card Fraud Dataset]"
        "(https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).*"
    )


if __name__ == "__main__":
    main()
