"""
Credit Card Fraud Detection — Streamlit App
Live prediction interface with multiple detection strategies and SHAP explainability.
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

STRATEGIES = {
    "High Recall (Catch Most Fraud)": {
        "threshold": 0.30,
        "description": "Flags more transactions to minimize missed fraud. Best for banks.",
        "icon": "🛡️",
    },
    "Balanced (Best F1)": {
        "threshold": 0.50,
        "description": "Balances catching fraud with minimizing false alarms. Good default.",
        "icon": "⚖️",
    },
    "High Precision (Fewer False Alarms)": {
        "threshold": 0.70,
        "description": "Only flags high-confidence fraud. Best for e-commerce.",
        "icon": "🎯",
    },
}

SLIDER_RANGES = {
    "V1": (-30.0, 10.0), "V2": (-20.0, 25.0), "V3": (-30.0, 10.0),
    "V4": (-5.0, 15.0), "V5": (-20.0, 15.0), "V6": (-10.0, 10.0),
    "V7": (-30.0, 30.0), "V8": (-30.0, 20.0), "V9": (-10.0, 10.0),
    "V10": (-25.0, 25.0), "V11": (-5.0, 15.0), "V12": (-20.0, 10.0),
    "V13": (-5.0, 10.0), "V14": (-20.0, 12.0), "V15": (-5.0, 10.0),
    "V16": (-15.0, 10.0), "V17": (-25.0, 10.0), "V18": (-10.0, 10.0),
    "V19": (-5.0, 10.0), "V20": (-10.0, 10.0), "V21": (-20.0, 20.0),
    "V22": (-10.0, 10.0), "V23": (-30.0, 20.0), "V24": (-5.0, 5.0),
    "V25": (-10.0, 10.0), "V26": (-5.0, 5.0), "V27": (-10.0, 10.0),
    "V28": (-10.0, 15.0),
}


@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None, None
    model = joblib.load(MODEL_PATH)
    features = joblib.load(FEATURES_PATH)
    return model, features


@st.cache_resource
def load_shap_explainer(_model):
    import shap
    return shap.TreeExplainer(_model)


def render_shap_explanation(explainer, input_df, feature_cols):
    import shap
    import matplotlib.pyplot as plt

    shap_values = explainer.shap_values(input_df)
    shap_vals = shap_values[0] if isinstance(shap_values, list) else shap_values[0]

    top_indices = np.argsort(np.abs(shap_vals))[-10:][::-1]
    top_features = [feature_cols[i] for i in top_indices]
    top_values = [shap_vals[i] for i in top_indices]

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ['#e74c3c' if v > 0 else '#2ecc71' for v in top_values]
    ax.barh(range(len(top_features)), top_values, color=colors, edgecolor='black', linewidth=0.3)
    ax.set_yticks(range(len(top_features)))
    ax.set_yticklabels(top_features)
    ax.invert_yaxis()
    ax.set_xlabel('SHAP Value (impact on fraud prediction)')
    ax.set_title('Why This Prediction Was Made')
    ax.axvline(x=0, color='black', linewidth=0.8)

    red_label = plt.Rectangle((0, 0), 1, 1, fc='#e74c3c', label='Pushes toward FRAUD')
    green_label = plt.Rectangle((0, 0), 1, 1, fc='#2ecc71', label='Pushes toward LEGITIMATE')
    ax.legend(handles=[red_label, green_label], loc='lower right', fontsize=8)

    plt.tight_layout()
    st.pyplot(fig)
    plt.close()


def preprocess_batch(batch_df):
    if 'Amount' in batch_df.columns and 'Amount_scaled' not in batch_df.columns:
        batch_df['Amount_scaled'] = (batch_df['Amount'] - 88.35) / 250.12
    if 'Time' in batch_df.columns and 'Time_scaled' not in batch_df.columns:
        batch_df['Time_scaled'] = (batch_df['Time'] - 94813.86) / 47488.15
    return batch_df


def main():
    st.title("Credit Card Fraud Detection")
    st.markdown("Real-time transaction fraud scoring powered by machine learning.")
    st.markdown("---")

    model, feature_cols = load_model()

    if model is None:
        st.error("Model not found. Run the notebook first to train and save the model.")
        return

    # --- Sidebar ---
    st.sidebar.header("Detection Strategy")
    strategy_name = st.sidebar.radio("Choose a strategy:", list(STRATEGIES.keys()), index=1)
    strategy = STRATEGIES[strategy_name]
    st.sidebar.markdown(f"{strategy['icon']} {strategy['description']}")
    st.sidebar.markdown("---")

    threshold = st.sidebar.slider(
        "Fine-tune threshold", min_value=0.05, max_value=0.95,
        value=strategy["threshold"], step=0.05,
        help="Lower = catch more fraud (more false alarms). Higher = fewer false alarms (might miss fraud)."
    )

    st.sidebar.markdown(f"**Active threshold:** `{threshold:.2f}`")
    st.sidebar.markdown("---")
    st.sidebar.header("About")
    st.sidebar.markdown(
        "Model trained on **284,807 credit card transactions** from the "
        "[Kaggle Credit Card Fraud Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). "
        "Features V1-V28 are PCA-transformed for privacy. Only Amount is in original form."
    )

    # --- Tabs ---
    tab1, tab2 = st.tabs(["Single Transaction", "Batch Upload"])

    with tab1:
        st.subheader("Analyze a Single Transaction")
        st.markdown("Adjust the sliders to simulate a transaction and get a fraud score.")

        col1, col2, col3 = st.columns(3)

        with col1:
            amount = st.number_input("Transaction Amount ($)", min_value=0.0,
                                     max_value=25000.0, value=150.0, step=10.0)
            time_val = st.slider("Time (seconds from first txn)", 0, 172800, 50000)
            v_vals = {}
            for i in range(1, 11):
                k = f"V{i}"
                lo, hi = SLIDER_RANGES[k]
                v_vals[k] = st.slider(k, lo, hi, 0.0, 0.1)

        with col2:
            for i in range(11, 21):
                k = f"V{i}"
                lo, hi = SLIDER_RANGES[k]
                v_vals[k] = st.slider(k, lo, hi, 0.0, 0.1)

        with col3:
            for i in range(21, 29):
                k = f"V{i}"
                lo, hi = SLIDER_RANGES[k]
                v_vals[k] = st.slider(k, lo, hi, 0.0, 0.1)

        if st.button("Analyze Transaction", type="primary", use_container_width=True):
            v_features = [v_vals[f"V{i}"] for i in range(1, 29)]
            amount_scaled = (amount - 88.35) / 250.12
            time_scaled = (time_val - 94813.86) / 47488.15

            input_data = np.array(v_features + [amount_scaled, time_scaled]).reshape(1, -1)
            input_df = pd.DataFrame(input_data, columns=feature_cols)

            fraud_prob = model.predict_proba(input_df)[0][1]
            prediction = "FRAUD" if fraud_prob >= threshold else "LEGITIMATE"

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

            st.caption(f"Threshold: {threshold:.2f} — {strategy_name}")

            if prediction == "FRAUD":
                st.warning("This transaction has been flagged as potentially fraudulent.")
            else:
                st.info("This transaction appears legitimate based on the model's analysis.")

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
                st.progress(min(risk_value, 1.0), text="Critical Risk")

            # SHAP
            st.markdown("### Why This Prediction?")
            st.markdown("Top features that influenced the model's decision:")
            with st.spinner("Computing explanation..."):
                try:
                    explainer = load_shap_explainer(model)
                    render_shap_explanation(explainer, input_df, feature_cols)
                except Exception as e:
                    st.warning(f"Could not generate SHAP explanation: {e}")

    with tab2:
        st.subheader("Batch Analysis")
        st.markdown("Upload a CSV file with transactions to analyze multiple at once.")

        uploaded_file = st.file_uploader("Upload CSV", type=['csv'])

        if uploaded_file is not None:
            batch_df = pd.read_csv(uploaded_file)
            st.write(f"Loaded {len(batch_df):,} transactions")

            batch_df = preprocess_batch(batch_df)
            missing_cols = [c for c in feature_cols if c not in batch_df.columns]

            if missing_cols:
                st.error(f"Missing columns: {missing_cols}")
            else:
                batch_probs = model.predict_proba(batch_df[feature_cols])[:, 1]
                batch_df['fraud_probability'] = batch_probs
                has_labels = 'Class' in batch_df.columns

                # Strategy comparison
                st.markdown("### Strategy Comparison")
                st.markdown("Same data, different business decisions:")

                comparison_data = []
                for sname, sinfo in STRATEGIES.items():
                    t = sinfo["threshold"]
                    preds = (batch_probs >= t).astype(int)
                    flagged = int(preds.sum())
                    row = {
                        "Strategy": f"{sinfo['icon']} {sname}",
                        "Threshold": f"{t:.2f}",
                        "Flagged as Fraud": f"{flagged:,}",
                        "Legitimate": f"{len(batch_df) - flagged:,}",
                    }
                    if has_labels:
                        y_true = batch_df['Class'].values
                        tp = int(((preds == 1) & (y_true == 1)).sum())
                        fp = int(((preds == 1) & (y_true == 0)).sum())
                        total_fraud = int(y_true.sum())
                        recall = tp / total_fraud * 100 if total_fraud > 0 else 0
                        precision = tp / flagged * 100 if flagged > 0 else 0
                        row["Fraud Caught"] = f"{tp}/{total_fraud} ({recall:.1f}%)"
                        row["False Alarms"] = f"{fp:,}"
                        row["Precision"] = f"{precision:.1f}%"
                    comparison_data.append(row)

                st.dataframe(pd.DataFrame(comparison_data), hide_index=True, width='stretch')

                if has_labels:
                    st.markdown(
                        "**High Recall** catches the most fraud but creates more false alarms. "
                        "**High Precision** has fewer false alarms but might miss some fraud. "
                        "Pick the strategy that fits your business."
                    )

                # Detailed results
                st.markdown("---")
                st.markdown(f"### Detailed Results — {strategy_name}")
                batch_df['prediction'] = ['FRAUD' if p >= threshold else 'LEGIT' for p in batch_probs]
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
                st.download_button("Download Results", csv, "fraud_results.csv", "text/csv")

    st.markdown("---")
    st.markdown(
        "*Built with Scikit-learn, XGBoost, SHAP, and Streamlit. "
        "Model trained on the [Kaggle Credit Card Fraud Dataset]"
        "(https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).*"
    )


if __name__ == "__main__":
    main()
