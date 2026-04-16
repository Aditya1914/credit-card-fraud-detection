# Credit Card Fraud Detection

An end-to-end machine learning pipeline for detecting fraudulent credit card transactions, built to handle extreme class imbalance (only 0.17% of transactions are fraud).

**[Live Demo](https://credit-card-fraud-detection-kebatmr5hk8lkhkk7iwd3e.streamlit.app/)**

## The Problem

Credit card fraud costs the global economy **$32+ billion annually**. The challenge isn't building a model — it's building one that works when 99.83% of transactions are legitimate. A naive model that always predicts "not fraud" achieves 99.83% accuracy but catches zero fraud.

This project tackles the imbalance problem head-on using SMOTE oversampling, proper evaluation metrics (precision-recall, not accuracy), and threshold tuning for real-world deployment.

## Results

| Model | ROC-AUC | Avg Precision | F1 Score |
|-------|---------|---------------|----------|
| Logistic Regression | ~0.97 | ~0.70 | ~0.72 |
| Random Forest | ~0.97 | ~0.80 | ~0.85 |
| **XGBoost** | **~0.98** | **~0.84** | **~0.87** |

*Results are approximate — run the notebook for exact values.*

## Key Techniques

- **SMOTE** — Synthetic oversampling to balance training data (only on train set, never test)
- **Threshold Tuning** — Optimizing the decision boundary for fraud/legitimate classification
- **SHAP Explainability** — Understanding *why* the model flags specific transactions
- **Cost Analysis** — Translating model performance into dollar impact (money saved vs lost)

## Project Structure

```
├── notebook.ipynb       # Full analysis: EDA → training → evaluation → SHAP
├── app.py               # Streamlit web app for live predictions
├── download_data.py     # Script to download the Kaggle dataset
├── requirements.txt     # Python dependencies
├── data/                # Dataset (not tracked in git)
└── models/              # Saved trained models
```

## Quick Start

```bash
# Clone and setup
git clone https://github.com/YOUR_USERNAME/credit-card-fraud-detection.git
cd credit-card-fraud-detection
pip install -r requirements.txt

# Download dataset
python download_data.py

# Run the notebook
jupyter notebook notebook.ipynb

# Launch the Streamlit app (after running the notebook)
streamlit run app.py
```

## Dataset

[Kaggle Credit Card Fraud Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) — 284,807 transactions by European cardholders in September 2013.

- **Features:** V1–V28 (PCA-transformed for privacy), Time, Amount
- **Target:** Class (0 = legitimate, 1 = fraud)
- **Imbalance:** 492 frauds out of 284,807 transactions (0.172%)

## Tech Stack

Python, Pandas, NumPy, Scikit-learn, XGBoost, imbalanced-learn (SMOTE), SHAP, Matplotlib, Seaborn, Streamlit
