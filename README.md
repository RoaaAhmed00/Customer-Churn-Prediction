# Customer Churn Prediction

A machine learning project that predicts telecom customer churn using the
[`aai510-group1/telco-customer-churn`](https://huggingface.co/datasets/aai510-group1/telco-customer-churn)
dataset from Hugging Face.

## Overview

The notebook covers the full pipeline:

- **Data loading**: pulls train/validation/test splits from Hugging Face and merges them.
- **Cleaning**: drops leaky/identifier columns (e.g. `Customer ID`, `Churn Score`, `Churn Reason`), fills missing categorical values.
- **Encoding**: binary label-encoding for two-category columns, one-hot encoding for the rest.
- **Feature selection**: correlation-based redundancy removal + `RFECV` (recursive feature elimination with cross-validation, optimized for F1 due to class imbalance).
- **Scaling**: `StandardScaler` applied to continuous features only.
- **Imbalance handling**: `RandomUnderSampler` to balance the majority class.
- **Modeling**: trains and compares 5 classifiers:
  - Logistic Regression
  - Decision Tree
  - Random Forest
  - K-Nearest Neighbors
  - Naive Bayes
- **Demo**: a Gradio interface for interactive predictions.

## Project structure

```
.
├── Customer_Churn_Prediction.ipynb   # Main notebook (EDA, preprocessing, modeling)
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup

```bash
git clone https://github.com/<your-username>/customer-churn-prediction.git
cd customer-churn-prediction
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

Launch Jupyter and open the notebook:

```bash
jupyter notebook Customer_Churn_Prediction.ipynb
```

Run all cells top to bottom. The dataset is downloaded automatically via the
`datasets` library on first run.

## Results

Model accuracies are compared at the end of the notebook (see the results
table cell). Random Forest is used for the final single-sample prediction
demo.

## Future work

- Wrap the trained model + Gradio interface into a standalone `app.py` for
  easy deployment (e.g. Hugging Face Spaces).
- Persist the trained model and preprocessing pipeline (`joblib`) so
  inference doesn't require retraining.
- Add cross-validation metrics (F1, ROC-AUC) beyond raw accuracy, given the
  class imbalance.

## License

MIT (or your choice — update this section).
