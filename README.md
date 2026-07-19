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
