# Credit Card Fraud Detection System

An end-to-end machine learning pipeline for detecting fraudulent credit card transactions.

## Tech Stack
- **Python 3.8+**
- **Scikit-learn** — Logistic Regression, Random Forest
- **Imbalanced-learn** — SMOTE oversampling
- **Pandas / NumPy** — data wrangling
- **Matplotlib / Seaborn** — visualisation

---

## Project Structure

```
credit_card_fraud_detection/
│
├── data/
│   ├── generate_dataset.py     # Generates synthetic dataset (or use real Kaggle data)
│   └── creditcard.csv          # Created after running generate_dataset.py
│
├── models/                     # Saved models & scaler (created at runtime)
│   ├── scaler.pkl
│   ├── logistic_regression.pkl
│   └── random_forest.pkl
│
├── outputs/                    # Plots (created at runtime)
│   ├── eda.png
│   ├── confusion_matrices.png
│   ├── roc_pr_curves.png
│   ├── metrics_comparison.png
│   └── feature_importances.png
│
├── fraud_detection.py          # Main pipeline (train + evaluate)
├── predict.py                  # Inference on new transactions
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate the dataset
```bash
cd data
python generate_dataset.py
cd ..
```

> **Using real data?**  
> Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it in `data/`. The pipeline uses the same column names.

### 3. Run the full pipeline
```bash
python fraud_detection.py
```

This will:
- Load and explore the data
- Apply **StandardScaler** for feature scaling
- Apply **SMOTE** to handle class imbalance (training set only)
- Train **Logistic Regression** and **Random Forest** models
- Evaluate with Precision, Recall, F1, and ROC-AUC
- Save all plots to `outputs/` and models to `models/`

### 4. Predict on new transactions
```bash
python predict.py              # Random Forest (default)
python predict.py --model lr   # Logistic Regression
```

---

## Pipeline Overview

```
Raw Data → Drop Time → StandardScaler → Train/Test Split
                                              │
                                       ┌──────┴──────┐
                                    Train           Test
                                       │               │
                                    SMOTE          (no SMOTE)
                                       │               │
                               ┌───────┴───────┐       │
                            Logistic     Random Forest  │
                            Regression         │        │
                               └───────┬───────┘        │
                                       │                │
                                  Predictions ──── Evaluation
                                                (Precision/Recall/F1/AUC)
```

---

## Key Design Choices

| Decision | Rationale |
|----------|-----------|
| SMOTE only on training data | Prevents data leakage from test set |
| StandardScaler | PCA-like V1–V28 features already scaled; Amount needs normalisation |
| Random Forest (100 trees) | Handles non-linearity; robust to noise |
| Logistic Regression baseline | Interpretable; good baseline for comparison |
| Precision + Recall + F1 | Accuracy is misleading on highly imbalanced datasets |

---

## Sample Results (Synthetic Data)

| Model | Precision (Fraud) | Recall (Fraud) | F1 (Fraud) | ROC-AUC |
|-------|:-----------------:|:--------------:|:----------:|:-------:|
| Logistic Regression | ~0.72 | ~0.83 | ~0.77 | ~0.97 |
| Random Forest | ~0.88 | ~0.85 | ~0.87 | ~0.98 |

> Results will vary on the real Kaggle dataset. Random Forest consistently outperforms Logistic Regression on fraud recall and F1.

---

## Real Dataset

For production-quality results, use the Kaggle dataset:
- URL: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
- ~284,807 transactions, 492 fraud cases (0.172%)
- Features V1–V28 are PCA-transformed for anonymisation

---

## Author
Built as a portfolio project demonstrating class-imbalance handling,
feature engineering, and model comparison for financial fraud detection.
