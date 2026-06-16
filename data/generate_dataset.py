"""
Script to generate a synthetic credit card fraud dataset
that mirrors the structure of real-world datasets (e.g., Kaggle's creditcard.csv).
"""

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

np.random.seed(42)

# Generate imbalanced dataset: 99.8% legit, 0.2% fraud
X, y = make_classification(
    n_samples=100_000,
    n_features=28,
    n_informative=15,
    n_redundant=5,
    n_classes=2,
    weights=[0.998, 0.002],
    flip_y=0,
    random_state=42
)

# Simulate 'Amount' and 'Time' columns (as in real dataset)
time_col = np.sort(np.random.uniform(0, 172800, 100_000))  # seconds in 48h
amount_col = np.abs(np.random.exponential(scale=88, size=100_000)).round(2)

# Make fraud transactions have slightly higher amounts on average
amount_col[y == 1] = np.abs(np.random.exponential(scale=120, size=y.sum())).round(2)

df = pd.DataFrame(X, columns=[f"V{i+1}" for i in range(28)])
df.insert(0, "Time", time_col)
df["Amount"] = amount_col
df["Class"] = y

df.to_csv("data/creditcard.csv", index=False)
print(f"Dataset saved. Shape: {df.shape}")
print(f"Fraud cases: {y.sum()} ({y.mean()*100:.3f}%)")
print(f"Legit cases: {(1-y).sum()} ({(1-y.mean())*100:.3f}%)")
