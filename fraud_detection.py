"""
Credit Card Fraud Detection - Main Pipeline
============================================
End-to-end ML pipeline for detecting fraudulent transactions.
Models: Logistic Regression, Random Forest
Imbalance handling: SMOTE
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    f1_score
)
from imblearn.over_sampling import SMOTE

warnings.filterwarnings("ignore")
os.makedirs("outputs", exist_ok=True)
os.makedirs("models", exist_ok=True)


# ──────────────────────────────────────────────
# 1. LOAD DATA
# ──────────────────────────────────────────────
def load_data(path: str = "data/creditcard.csv") -> pd.DataFrame:
    print("=" * 60)
    print("  CREDIT CARD FRAUD DETECTION PIPELINE")
    print("=" * 60)
    print(f"\n[1/6] Loading dataset from '{path}' ...")
    df = pd.read_csv(path)
    print(f"      Shape : {df.shape}")
    print(f"      Fraud : {df['Class'].sum():,} ({df['Class'].mean()*100:.3f}%)")
    print(f"      Legit : {(df['Class'] == 0).sum():,} ({(1 - df['Class'].mean())*100:.3f}%)")
    return df


# ──────────────────────────────────────────────
# 2. EDA PLOTS
# ──────────────────────────────────────────────
def eda(df: pd.DataFrame) -> None:
    print("\n[2/6] Generating EDA plots ...")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4))

    # Class distribution
    labels = ["Legit (0)", "Fraud (1)"]
    counts = df["Class"].value_counts().sort_index()
    axes[0].bar(labels, counts, color=["#2196F3", "#F44336"], edgecolor="black", width=0.4)
    axes[0].set_title("Class Distribution", fontsize=13, fontweight="bold")
    axes[0].set_ylabel("Count")
    for i, v in enumerate(counts):
        axes[0].text(i, v + 100, f"{v:,}", ha="center", fontsize=10)

    # Transaction Amount distribution
    axes[1].hist(df[df["Class"] == 0]["Amount"], bins=60, alpha=0.7,
                 color="#2196F3", label="Legit", density=True)
    axes[1].hist(df[df["Class"] == 1]["Amount"], bins=60, alpha=0.7,
                 color="#F44336", label="Fraud", density=True)
    axes[1].set_title("Transaction Amount Distribution", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Amount (USD)")
    axes[1].set_ylabel("Density")
    axes[1].legend()
    axes[1].set_xlim(0, 600)

    # Correlation heatmap (top features)
    top_feats = [f"V{i}" for i in range(1, 11)] + ["Amount", "Class"]
    corr = df[top_feats].corr()
    sns.heatmap(corr, ax=axes[2], cmap="coolwarm", center=0,
                linewidths=0.3, annot=False, fmt=".2f", cbar_kws={"shrink": 0.8})
    axes[2].set_title("Feature Correlation (V1–V10)", fontsize=13, fontweight="bold")

    plt.suptitle("Exploratory Data Analysis — Credit Card Fraud Detection",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig("outputs/eda.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("      Saved  → outputs/eda.png")


# ──────────────────────────────────────────────
# 3. PREPROCESSING
# ──────────────────────────────────────────────
def preprocess(df: pd.DataFrame):
    print("\n[3/6] Preprocessing ...")

    # Drop 'Time' (not useful as-is); scale 'Amount'
    df = df.drop(columns=["Time"])

    X = df.drop(columns=["Class"])
    y = df["Class"]

    # Train/test split before SMOTE to prevent data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Feature scaling
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    joblib.dump(scaler, "models/scaler.pkl")

    print(f"      Train size : {X_train.shape[0]:,}  |  Test size : {X_test.shape[0]:,}")
    print(f"      Fraud in train (before SMOTE): {y_train.sum():,} ({y_train.mean()*100:.2f}%)")

    # SMOTE — only on training data
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    print(f"      Train size after SMOTE : {X_train_res.shape[0]:,}")
    print(f"      Fraud in train (after SMOTE): {y_train_res.sum():,} ({y_train_res.mean()*100:.2f}%)")

    return X_train_res, X_test, y_train_res, y_test, scaler


# ──────────────────────────────────────────────
# 4. TRAIN MODELS
# ──────────────────────────────────────────────
def train_models(X_train, y_train) -> dict:
    print("\n[4/6] Training models ...")

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=500, random_state=42, solver="lbfgs"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, max_depth=12,
            random_state=42, n_jobs=-1
        )
    }

    trained = {}
    for name, model in models.items():
        print(f"      Training {name} ...", end=" ", flush=True)
        model.fit(X_train, y_train)
        trained[name] = model
        slug = name.lower().replace(" ", "_")
        joblib.dump(model, f"models/{slug}.pkl")
        print("done.")

    return trained


# ──────────────────────────────────────────────
# 5. EVALUATE MODELS
# ──────────────────────────────────────────────
def evaluate(models: dict, X_test, y_test) -> dict:
    print("\n[5/6] Evaluating models ...")
    results = {}

    for name, model in models.items():
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        report = classification_report(y_test, y_pred,
                                       target_names=["Legit", "Fraud"],
                                       output_dict=True)
        roc_auc = roc_auc_score(y_test, y_prob)
        f1 = f1_score(y_test, y_pred)

        results[name] = {
            "model": model,
            "y_pred": y_pred,
            "y_prob": y_prob,
            "report": report,
            "roc_auc": roc_auc,
            "f1": f1
        }

        print(f"\n  ── {name} ──")
        print(classification_report(y_test, y_pred, target_names=["Legit", "Fraud"]))
        print(f"  ROC-AUC : {roc_auc:.4f}")

    return results


# ──────────────────────────────────────────────
# 6. VISUALISE RESULTS
# ──────────────────────────────────────────────
def visualise(results: dict, y_test) -> None:
    print("\n[6/6] Generating result plots ...")

    n = len(results)
    names = list(results.keys())
    colors = ["#3F51B5", "#E91E63"]

    # ── Figure 1: Confusion Matrices ──
    fig, axes = plt.subplots(1, n, figsize=(7 * n, 5))
    if n == 1:
        axes = [axes]

    for ax, (name, res), color in zip(axes, results.items(), colors):
        cm = confusion_matrix(y_test, res["y_pred"])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["Legit", "Fraud"],
                    yticklabels=["Legit", "Fraud"],
                    linewidths=0.5, cbar=False,
                    annot_kws={"size": 14, "weight": "bold"})
        ax.set_title(f"{name}\nConfusion Matrix", fontsize=12, fontweight="bold")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")

    plt.suptitle("Model Comparison — Confusion Matrices", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("outputs/confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("      Saved  → outputs/confusion_matrices.png")

    # ── Figure 2: ROC Curves ──
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for (name, res), color in zip(results.items(), colors):
        fpr, tpr, _ = roc_curve(y_test, res["y_prob"])
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={res['roc_auc']:.4f})",
                     color=color, lw=2)
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, label="Random")
    axes[0].set_title("ROC Curve", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # ── Precision-Recall Curves ──
    for (name, res), color in zip(results.items(), colors):
        prec, rec, _ = precision_recall_curve(y_test, res["y_prob"])
        axes[1].plot(rec, prec, label=name, color=color, lw=2)
    axes[1].set_title("Precision-Recall Curve", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.suptitle("Model Comparison — ROC & Precision-Recall Curves",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("outputs/roc_pr_curves.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("      Saved  → outputs/roc_pr_curves.png")

    # ── Figure 3: Metrics Bar Chart ──
    metric_names = ["Precision (Fraud)", "Recall (Fraud)", "F1 (Fraud)", "ROC-AUC"]
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(metric_names))
    width = 0.35

    for i, (name, res) in enumerate(results.items()):
        vals = [
            res["report"]["Fraud"]["precision"],
            res["report"]["Fraud"]["recall"],
            res["report"]["Fraud"]["f1-score"],
            res["roc_auc"]
        ]
        bars = ax.bar(x + i * width, vals, width, label=name,
                      color=colors[i], edgecolor="black", alpha=0.85)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.005,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x + width / 2)
    ax.set_xticklabels(metric_names)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Model Performance Comparison (Fraud Class)",
                 fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig("outputs/metrics_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("      Saved  → outputs/metrics_comparison.png")

    # ── Feature Importance (Random Forest) ──
    if "Random Forest" in results:
        rf = results["Random Forest"]["model"]
        feat_cols = [f"V{i+1}" for i in range(28)] + ["Amount"]
        importances = pd.Series(rf.feature_importances_, index=feat_cols)
        top15 = importances.sort_values(ascending=False).head(15)

        fig, ax = plt.subplots(figsize=(10, 5))
        top15.sort_values().plot(kind="barh", ax=ax, color="#4CAF50", edgecolor="black")
        ax.set_title("Random Forest — Top 15 Feature Importances",
                     fontsize=13, fontweight="bold")
        ax.set_xlabel("Importance Score")
        ax.grid(axis="x", alpha=0.3)
        plt.tight_layout()
        plt.savefig("outputs/feature_importances.png", dpi=150, bbox_inches="tight")
        plt.close()
        print("      Saved  → outputs/feature_importances.png")


# ──────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────
def main():
    df = load_data()
    eda(df)
    X_train, X_test, y_train, y_test, scaler = preprocess(df)
    models = train_models(X_train, y_train)
    results = evaluate(models, X_test, y_test)
    visualise(results, y_test)

    print("\n" + "=" * 60)
    print("  PIPELINE COMPLETE")
    print("=" * 60)
    print("  Models  → models/")
    print("  Plots   → outputs/")
    print("  Run predict.py to classify new transactions.")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
