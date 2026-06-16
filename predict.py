"""
predict.py — Classify new transactions using saved models
Usage:
    python predict.py
    python predict.py --model lr        (Logistic Regression)
    python predict.py --model rf        (Random Forest, default)
"""

import argparse
import numpy as np
import joblib
import pandas as pd


FEATURE_COLS = [f"V{i+1}" for i in range(28)] + ["Amount"]


def load_artifacts(model_choice: str = "rf"):
    scaler = joblib.load("models/scaler.pkl")
    path = {
        "rf": "models/random_forest.pkl",
        "lr": "models/logistic_regression.pkl"
    }[model_choice]
    model = joblib.load(path)
    return scaler, model


def predict(transactions: pd.DataFrame, model_choice: str = "rf") -> pd.DataFrame:
    scaler, model = load_artifacts(model_choice)

    X = transactions[FEATURE_COLS].copy()
    X_scaled = scaler.transform(X)

    preds = model.predict(X_scaled)
    probs = model.predict_proba(X_scaled)[:, 1]

    out = transactions.copy()
    out["Prediction"] = preds
    out["Fraud_Probability"] = probs.round(4)
    out["Label"] = out["Prediction"].map({0: "LEGIT", 1: "FRAUD"})
    return out


def demo():
    """Generate a few synthetic transactions and predict."""
    np.random.seed(7)
    n = 5
    data = {col: np.random.randn(n) for col in [f"V{i+1}" for i in range(28)]}
    data["Amount"] = np.abs(np.random.exponential(scale=80, size=n)).round(2)
    df = pd.DataFrame(data)

    print("\n── Demo Predictions (Random Forest) ──\n")
    result = predict(df, model_choice="rf")
    print(result[["Amount", "Fraud_Probability", "Label"]].to_string(index=False))
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["rf", "lr"], default="rf",
                        help="rf = Random Forest | lr = Logistic Regression")
    args = parser.parse_args()
    demo()
