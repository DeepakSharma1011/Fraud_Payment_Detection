"""
Local Machine Learning Training, Evaluation & Report Generation Pipeline
Project: Credit Card Fraud Detection Using Machine Learning

This script mirrors the exact preprocessing, imbalance handling, training,
evaluation, and artifact-saving logic used in Google Colab
(`notebooks/Credit_Card_Fraud_Detection.ipynb`).

Usage:
    python train_model.py
    python train_model.py --dataset dataset/creditcard.csv
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# Exact 30 input features in strict order (Class is strictly excluded)
FEATURE_NAMES: List[str] = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
TARGET_COL = "Class"
RANDOM_STATE = 42

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_PATH = BASE_DIR / "dataset" / "creditcard.csv"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
GRAPHS_DIR = REPORTS_DIR / "graphs"
RESULTS_DIR = REPORTS_DIR / "results"


def setup_logging(log_path: Path) -> logging.Logger:
    """Configure console and file logging."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("fraud_training")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def ensure_directories() -> None:
    """Create all required output directories automatically."""
    for folder in [
        BASE_DIR / "dataset",
        MODELS_DIR,
        BASE_DIR / "database",
        REPORTS_DIR,
        GRAPHS_DIR,
        RESULTS_DIR,
    ]:
        folder.mkdir(parents=True, exist_ok=True)


def load_and_clean_dataset(
    dataset_path: Path, logger: logging.Logger
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load creditcard.csv, validate schema, inspect stats, and clean duplicates."""
    if not dataset_path.exists():
        msg = (
            f"\n[ERROR] Dataset file not found at: {dataset_path}\n"
            "Please download the official Kaggle Credit Card Fraud Detection dataset:\n"
            "  https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud\n"
            f"Place 'creditcard.csv' inside: {dataset_path.parent}\n"
            "Do not substitute another dataset.\n"
        )
        logger.error(msg)
        raise FileNotFoundError(msg)

    logger.info("Loading dataset from %s ...", dataset_path)
    df = pd.read_csv(dataset_path)
    expected_cols = FEATURE_NAMES + [TARGET_COL]
    missing_cols = [c for c in expected_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")

    df = df[expected_cols].copy()
    initial_rows, initial_cols = df.shape
    missing_values_total = int(df.isna().sum().sum())
    target_missing = int(df[TARGET_COL].isna().sum())
    if target_missing > 0:
        df = df.dropna(subset=[TARGET_COL]).copy()
        logger.warning("Dropped %d rows with missing target '%s'.", target_missing, TARGET_COL)

    df[TARGET_COL] = df[TARGET_COL].astype(int)
    invalid_targets = set(df[TARGET_COL].unique()) - {0, 1}
    if invalid_targets:
        raise ValueError(f"Target column '{TARGET_COL}' contains invalid values: {invalid_targets}")

    duplicate_count = int(df.duplicated().sum())
    if duplicate_count > 0:
        # Removing exact duplicate rows before splitting prevents train/test leakage.
        df = df.drop_duplicates().reset_index(drop=True)
        logger.info("Removed %d exact duplicate rows prior to train-test split.", duplicate_count)
    else:
        logger.info("No exact duplicate rows found.")

    cleaned_rows = len(df)
    class_counts = df[TARGET_COL].value_counts().to_dict()
    genuine_count = int(class_counts.get(0, 0))
    fraud_count = int(class_counts.get(1, 0))
    fraud_pct = (fraud_count / cleaned_rows * 100.0) if cleaned_rows else 0.0

    dataset_stats = {
        "initial_rows": int(initial_rows),
        "initial_columns": int(initial_cols),
        "missing_values_total": missing_values_total,
        "target_missing_dropped": target_missing,
        "duplicates_removed": duplicate_count,
        "cleaned_rows": int(cleaned_rows),
        "genuine_count": genuine_count,
        "fraud_count": fraud_count,
        "fraud_percentage": round(fraud_pct, 4),
        "amount_mean": round(float(df["Amount"].mean()), 4),
        "amount_median": round(float(df["Amount"].median()), 4),
        "amount_max": round(float(df["Amount"].max()), 4),
        "fraud_amount_mean": round(float(df.loc[df[TARGET_COL] == 1, "Amount"].mean()), 4)
        if fraud_count
        else 0.0,
        "genuine_amount_mean": round(float(df.loc[df[TARGET_COL] == 0, "Amount"].mean()), 4)
        if genuine_count
        else 0.0,
        "feature_dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
    }

    logger.info(
        "Dataset Summary | Initial: (%d, %d) | Duplicates Removed: %d | Cleaned: %d | Genuine: %d | Fraud: %d (%.4f%%)",
        initial_rows,
        initial_cols,
        duplicate_count,
        cleaned_rows,
        genuine_count,
        fraud_count,
        fraud_pct,
    )
    return df, dataset_stats


def build_preprocessing_pipeline() -> Pipeline:
    """Create a reusable preprocessing pipeline fitted strictly on training data."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )


def generate_eda_graphs(df: pd.DataFrame, graphs_dir: Path, logger: logging.Logger) -> Dict[str, Path]:
    """Generate and save high-resolution EDA visualizations from real data."""
    sns.set_theme(style="darkgrid")
    saved: Dict[str, Path] = {}

    class_counts = df[TARGET_COL].value_counts().sort_index()
    labels = ["Genuine (0)", "Fraudulent (1)"]
    counts = [int(class_counts.get(0, 0)), int(class_counts.get(1, 0))]

    # 1. Fraud vs Genuine Distribution Bar Chart
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, counts, color=["#2563eb", "#ef4444"], edgecolor="#1e293b")
    ax.set_title("Fraud vs Genuine Transaction Distribution", fontsize=14, fontweight="bold")
    ax.set_xlabel("Transaction Class")
    ax.set_ylabel("Number of Transactions")
    for bar, count in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{count:,}",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )
    fig.tight_layout()
    p = graphs_dir / "fraud_vs_genuine.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    saved["fraud_vs_genuine"] = p

    # 2. Class Distribution Pie Chart
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.pie(
        counts,
        labels=labels,
        autopct="%1.3f%%",
        colors=["#3b82f6", "#ef4444"],
        startangle=140,
        explode=(0, 0.08),
    )
    ax.set_title("Class Distribution Pie Chart", fontsize=14, fontweight="bold")
    ax.legend(labels, loc="best")
    fig.tight_layout()
    p = graphs_dir / "class_distribution.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    saved["class_distribution"] = p

    # 3. Transaction Amount Distribution (All, Fraud, Genuine)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    sns.histplot(df["Amount"], bins=50, ax=axes[0], color="#3b82f6", log_scale=(False, True))
    axes[0].set_title("All Transaction Amounts (Log Y)")
    axes[0].set_xlabel("Amount")
    axes[0].set_ylabel("Frequency (log)")

    fraud_df = df[df[TARGET_COL] == 1]
    genuine_df = df[df[TARGET_COL] == 0]

    sns.histplot(fraud_df["Amount"], bins=40, ax=axes[1], color="#ef4444")
    axes[1].set_title("Fraudulent Transaction Amounts")
    axes[1].set_xlabel("Amount")
    axes[1].set_ylabel("Frequency")

    sns.histplot(genuine_df["Amount"], bins=50, ax=axes[2], color="#10b981", log_scale=(False, True))
    axes[2].set_title("Genuine Transaction Amounts (Log Y)")
    axes[2].set_xlabel("Amount")
    axes[2].set_ylabel("Frequency (log)")

    fig.suptitle("Transaction Amount Distributions", fontsize=15, fontweight="bold")
    fig.tight_layout()
    p = graphs_dir / "transaction_amount_distribution.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    saved["transaction_amount_distribution"] = p

    # 4. Transaction Time Distribution by Class
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.kdeplot(genuine_df["Time"], label="Genuine (0)", color="#2563eb", fill=True, alpha=0.3, ax=ax)
    if len(fraud_df) > 1:
        sns.kdeplot(fraud_df["Time"], label="Fraudulent (1)", color="#ef4444", fill=True, alpha=0.35, ax=ax)
    ax.set_title("Transaction Time Distribution: Genuine vs Fraudulent", fontsize=14, fontweight="bold")
    ax.set_xlabel("Elapsed Time (seconds)")
    ax.set_ylabel("Density")
    ax.legend()
    fig.tight_layout()
    p = graphs_dir / "transaction_time_distribution.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    saved["transaction_time_distribution"] = p

    # 5. Correlation Heatmap
    fig, ax = plt.subplots(figsize=(14, 11))
    corr = df.corr(numeric_only=True)
    sns.heatmap(corr, cmap="coolwarm", center=0, linewidths=0.2, ax=ax)
    ax.set_title("Feature Correlation Heatmap", fontsize=15, fontweight="bold")
    fig.tight_layout()
    p = graphs_dir / "correlation_heatmap.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    saved["correlation_heatmap"] = p

    # 6. Top Correlated PCA Feature Distributions
    target_corr = corr[TARGET_COL].drop(TARGET_COL).abs().sort_values(ascending=False)
    top_features = target_corr.head(6).index.tolist()
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for ax, feat in zip(axes.ravel(), top_features):
        sns.kdeplot(genuine_df[feat], label="Genuine", color="#2563eb", ax=ax)
        if len(fraud_df) > 1:
            sns.kdeplot(fraud_df[feat], label="Fraud", color="#ef4444", ax=ax)
        ax.set_title(f"Distribution of {feat}")
        ax.set_xlabel(feat)
        ax.set_ylabel("Density")
        ax.legend()
    fig.suptitle("Top Class-Correlated Feature Distributions", fontsize=15, fontweight="bold")
    fig.tight_layout()
    p = graphs_dir / "feature_distribution_analysis.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    saved["feature_distribution_analysis"] = p

    logger.info("Generated %d EDA visualizations in %s", len(saved), graphs_dir)
    return saved


def _select_best_threshold_on_validation(
    y_val: np.ndarray, val_scores: np.ndarray
) -> Tuple[float, float]:
    """Tune classification threshold strictly on validation predictions (never test data)."""
    best_threshold = 0.50
    best_f1 = -1.0
    for thr in np.arange(0.10, 0.91, 0.05):
        preds = (val_scores >= thr).astype(int)
        score = f1_score(y_val, preds, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_threshold = float(round(thr, 2))
    return best_threshold, float(best_f1)


def _evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_scores: np.ndarray,
) -> Dict[str, Any]:
    """Compute comprehensive binary classification metrics without fabricating values."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Genuine", "Fraudulent"],
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_scores)),
        "pr_auc": float(average_precision_score(y_true, y_scores)),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "classification_report": report_dict,
    }


def _select_best_model_name(comparison_rows: List[Dict[str, Any]]) -> str:
    """
    Select the best model using fraud-relevant metrics (PR-AUC, F1, Recall, Precision)
    rather than accuracy alone, which is misleading on imbalanced fraud datasets.
    """
    def composite_score(row: Dict[str, Any]) -> float:
        return (
            0.35 * row["pr_auc"]
            + 0.30 * row["f1_score"]
            + 0.25 * row["recall"]
            + 0.10 * row["precision"]
        )

    best_row = max(comparison_rows, key=composite_score)
    return str(best_row["model_name"])


def train_and_evaluate(
    df: pd.DataFrame,
    dataset_stats: Dict[str, Any],
    logger: logging.Logger,
) -> Dict[str, Any]:
    """Execute full leakage-free ML training, validation tuning, and test evaluation."""
    X = df[FEATURE_NAMES].copy()
    y = df[TARGET_COL].astype(int).values

    # Stratified split keeping test set completely untouched
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    logger.info(
        "Stratified split complete | Train: %d (fraud=%d) | Untouched Test: %d (fraud=%d)",
        len(X_train),
        int(y_train.sum()),
        len(X_test),
        int(y_test.sum()),
    )

    # Fit preprocessing strictly on X_train
    preprocessing_pipeline = build_preprocessing_pipeline()
    X_train_proc = preprocessing_pipeline.fit_transform(X_train)
    X_test_proc = preprocessing_pipeline.transform(X_test)

    # Validation split inside X_train for imbalance comparison & threshold tuning
    X_tr_proc, X_val_proc, y_tr, y_val = train_test_split(
        X_train_proc, y_train, test_size=0.20, random_state=RANDOM_STATE, stratify=y_train
    )

    # Determine safe SMOTE sampling strategy given training minority count
    minority_tr = int(y_tr.sum())
    majority_tr = int(len(y_tr) - minority_tr)
    k_neighbors = min(5, max(1, minority_tr - 1))
    # Target 20% minority ratio if majority is much larger, otherwise 1.0
    smote_ratio = 0.2 if (minority_tr / max(1, majority_tr)) < 0.2 else 1.0

    # Compare Class Weights vs SMOTE on validation split (Logistic Regression)
    lr_cw_val = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)
    lr_cw_val.fit(X_tr_proc, y_tr)
    lr_cw_scores = lr_cw_val.predict_proba(X_val_proc)[:, 1]
    lr_cw_pr_auc = average_precision_score(y_val, lr_cw_scores)

    lr_smote_pipe = ImbPipeline(
        steps=[
            ("smote", SMOTE(sampling_strategy=smote_ratio, k_neighbors=k_neighbors, random_state=RANDOM_STATE)),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )
    lr_smote_pipe.fit(X_tr_proc, y_tr)
    lr_smote_scores = lr_smote_pipe.predict_proba(X_val_proc)[:, 1]
    lr_smote_pr_auc = average_precision_score(y_val, lr_smote_scores)
    logger.info(
        "Validation Imbalance Strategy Check (LogReg PR-AUC) | Class Weights: %.4f | SMOTE: %.4f",
        lr_cw_pr_auc,
        lr_smote_pr_auc,
    )

    # Model specifications (fair comparison on same X_train_proc -> X_test_proc)
    minority_train = int(y_train.sum())
    k_train = min(5, max(1, minority_train - 1))
    majority_train = int(len(y_train) - minority_train)
    smote_train_ratio = 0.2 if (minority_train / max(1, majority_train)) < 0.2 else 1.0

    model_specs: Dict[str, Dict[str, Any]] = {
        "Logistic Regression": {
            "estimator": LogisticRegression(
                max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
            ),
            "use_smote": False,
            "imbalance_method": "Class Weights (balanced)",
        },
        "Decision Tree": {
            "estimator": DecisionTreeClassifier(
                max_depth=10,
                min_samples_leaf=5,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
            "use_smote": False,
            "imbalance_method": "Class Weights (balanced)",
        },
        "Random Forest": {
            "estimator": RandomForestClassifier(
                n_estimators=100,
                max_depth=16,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
            "use_smote": False,
            "imbalance_method": "Class Weights (balanced_subsample)",
        },
        "Gradient Boosting": {
            "estimator": GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=3,
                subsample=0.8,
                random_state=RANDOM_STATE,
            ),
            "use_smote": True,
            "imbalance_method": f"SMOTE (sampling_strategy={smote_train_ratio}, train-only)",
        },
    }

    trained_models: Dict[str, Any] = {}
    tuned_thresholds: Dict[str, float] = {}
    comparison_rows: List[Dict[str, Any]] = []
    classification_reports: List[Dict[str, Any]] = []
    roc_data: Dict[str, Dict[str, List[float]]] = {}
    pr_data: Dict[str, Dict[str, List[float]]] = {}
    test_scores_by_model: Dict[str, np.ndarray] = {}
    test_preds_by_model: Dict[str, np.ndarray] = {}

    for model_name, spec in model_specs.items():
        logger.info("Training %s (%s)...", model_name, spec["imbalance_method"])

        # Step A: Tune threshold strictly on validation fold inside X_train
        val_est = clone(spec["estimator"])
        if spec["use_smote"]:
            val_pipe = ImbPipeline(
                steps=[
                    ("smote", SMOTE(sampling_strategy=smote_ratio, k_neighbors=k_neighbors, random_state=RANDOM_STATE)),
                    ("clf", val_est),
                ]
            )
            val_pipe.fit(X_tr_proc, y_tr)
            val_scores = val_pipe.predict_proba(X_val_proc)[:, 1]
        else:
            val_est.fit(X_tr_proc, y_tr)
            val_scores = val_est.predict_proba(X_val_proc)[:, 1]

        best_thr, val_f1 = _select_best_threshold_on_validation(y_val, val_scores)
        tuned_thresholds[model_name] = best_thr

        # Step B: Fit final estimator on full X_train_proc (SMOTE applied strictly to training data only)
        final_est = clone(spec["estimator"])
        if spec["use_smote"]:
            train_pipe = ImbPipeline(
                steps=[
                    ("smote", SMOTE(sampling_strategy=smote_train_ratio, k_neighbors=k_train, random_state=RANDOM_STATE)),
                    ("clf", final_est),
                ]
            )
            train_pipe.fit(X_train_proc, y_train)
            fitted_classifier = train_pipe.named_steps["clf"]
        else:
            final_est.fit(X_train_proc, y_train)
            fitted_classifier = final_est

        trained_models[model_name] = fitted_classifier

        # Step C: Evaluate strictly on untouched X_test_proc
        test_scores = fitted_classifier.predict_proba(X_test_proc)[:, 1]
        test_preds = (test_scores >= best_thr).astype(int)
        test_scores_by_model[model_name] = test_scores
        test_preds_by_model[model_name] = test_preds

        metrics = _evaluate_predictions(y_test, test_preds, test_scores)
        fpr, tpr, _ = roc_curve(y_test, test_scores)
        prec_curve, rec_curve, _ = precision_recall_curve(y_test, test_scores)
        roc_data[model_name] = {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "auc": metrics["roc_auc"]}
        pr_data[model_name] = {
            "precision": prec_curve.tolist(),
            "recall": rec_curve.tolist(),
            "pr_auc": metrics["pr_auc"],
        }

        row = {
            "model_name": model_name,
            "imbalance_method": spec["imbalance_method"],
            "threshold": best_thr,
            "val_f1_at_threshold": round(val_f1, 4),
            "accuracy": round(metrics["accuracy"], 4),
            "precision": round(metrics["precision"], 4),
            "recall": round(metrics["recall"], 4),
            "f1_score": round(metrics["f1_score"], 4),
            "roc_auc": round(metrics["roc_auc"], 4),
            "pr_auc": round(metrics["pr_auc"], 4),
            "confusion_matrix": metrics["confusion_matrix"],
        }
        comparison_rows.append(row)

        for label_key in ["Genuine", "Fraudulent", "macro avg", "weighted avg"]:
            cls_metrics = metrics["classification_report"].get(label_key, {})
            classification_reports.append(
                {
                    "model_name": model_name,
                    "class_or_avg": label_key,
                    "precision": round(float(cls_metrics.get("precision", 0.0)), 4),
                    "recall": round(float(cls_metrics.get("recall", 0.0)), 4),
                    "f1_score": round(float(cls_metrics.get("f1-score", 0.0)), 4),
                    "support": int(cls_metrics.get("support", 0)),
                }
            )

        logger.info(
            "%s | Thr=%.2f | Acc=%.4f | Prec=%.4f | Rec=%.4f | F1=%.4f | ROC-AUC=%.4f | PR-AUC=%.4f",
            model_name,
            best_thr,
            row["accuracy"],
            row["precision"],
            row["recall"],
            row["f1_score"],
            row["roc_auc"],
            row["pr_auc"],
        )

    best_model_name = _select_best_model_name(comparison_rows)
    best_model = trained_models[best_model_name]
    best_threshold = tuned_thresholds[best_model_name]
    best_row = next(r for r in comparison_rows if r["model_name"] == best_model_name)

    logger.info(
        "Selected Best Model: %s (PR-AUC=%.4f, F1=%.4f, Recall=%.4f, Precision=%.4f, Threshold=%.2f)",
        best_model_name,
        best_row["pr_auc"],
        best_row["f1_score"],
        best_row["recall"],
        best_row["precision"],
        best_threshold,
    )

    # Feature importance extraction for supported models
    feature_importance: List[Dict[str, Any]] = []
    if hasattr(best_model, "feature_importances_"):
        importances = best_model.feature_importances_
        feature_importance = sorted(
            [
                {"feature": feat, "importance": round(float(imp), 6)}
                for feat, imp in zip(FEATURE_NAMES, importances)
            ],
            key=lambda x: x["importance"],
            reverse=True,
        )
    elif hasattr(best_model, "coef_"):
        coefs = np.abs(best_model.coef_[0])
        feature_importance = sorted(
            [
                {"feature": feat, "importance": round(float(val), 6)}
                for feat, val in zip(FEATURE_NAMES, coefs)
            ],
            key=lambda x: x["importance"],
            reverse=True,
        )

    # Extract actual sample transactions from the untouched test set for UI demo
    sample_transactions: List[Dict[str, Any]] = []
    test_reset_X = X_test.reset_index(drop=True)
    genuine_indices = np.where(y_test == 0)[0]
    fraud_indices = np.where(y_test == 1)[0]
    if len(genuine_indices) > 0:
        idx = int(genuine_indices[0])
        row_dict = {col: round(float(test_reset_X.loc[idx, col]), 6) for col in FEATURE_NAMES}
        sample_transactions.append(
            {
                "name": "Test Set Genuine Sample #1",
                "actual_class_label": "Genuine",
                "features": row_dict,
            }
        )
    if len(fraud_indices) > 0:
        idx = int(fraud_indices[0])
        row_dict = {col: round(float(test_reset_X.loc[idx, col]), 6) for col in FEATURE_NAMES}
        sample_transactions.append(
            {
                "name": "Test Set Fraudulent Sample #1",
                "actual_class_label": "Fraudulent",
                "features": row_dict,
            }
        )

    return {
        "preprocessing_pipeline": preprocessing_pipeline,
        "trained_models": trained_models,
        "best_model_name": best_model_name,
        "best_model": best_model,
        "best_threshold": best_threshold,
        "best_metrics": best_row,
        "comparison_rows": comparison_rows,
        "classification_reports": classification_reports,
        "roc_data": roc_data,
        "pr_data": pr_data,
        "feature_importance": feature_importance,
        "dataset_stats": dataset_stats,
        "sample_transactions": sample_transactions,
        "test_predictions_df": pd.DataFrame(
            {
                "actual_class": y_test,
                "predicted_class": test_preds_by_model[best_model_name],
                "fraud_score": np.round(test_scores_by_model[best_model_name], 6),
            }
        ),
        "imbalance_check": {
            "logreg_class_weights_val_pr_auc": round(float(lr_cw_pr_auc), 4),
            "logreg_smote_val_pr_auc": round(float(lr_smote_pr_auc), 4),
        },
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
    }


def generate_evaluation_graphs(
    results: Dict[str, Any], graphs_dir: Path, logger: logging.Logger
) -> Dict[str, Path]:
    """Save confusion matrices, ROC curve, PR curve, comparison chart, and feature importance."""
    saved: Dict[str, Path] = {}
    sns.set_theme(style="whitegrid")

    # 1. Confusion matrices for all 4 models
    slug_map = {
        "Logistic Regression": "logistic_regression_confusion_matrix.png",
        "Decision Tree": "decision_tree_confusion_matrix.png",
        "Random Forest": "random_forest_confusion_matrix.png",
        "Gradient Boosting": "gradient_boosting_confusion_matrix.png",
    }
    for row in results["comparison_rows"]:
        name = row["model_name"]
        cm_dict = row["confusion_matrix"]
        cm_arr = np.array([[cm_dict["tn"], cm_dict["fp"]], [cm_dict["fn"], cm_dict["tp"]]])
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(
            cm_arr,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Predicted Genuine (0)", "Predicted Fraud (1)"],
            yticklabels=["Actual Genuine (0)", "Actual Fraud (1)"],
            ax=ax,
        )
        ax.set_title(f"{name} Confusion Matrix (Threshold={row['threshold']:.2f})", fontweight="bold")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        fig.tight_layout()
        p = graphs_dir / slug_map.get(name, f"{name.lower().replace(' ', '_')}_confusion_matrix.png")
        fig.savefig(p, dpi=300)
        plt.close(fig)
        saved[f"cm_{name}"] = p

    # 2. Combined ROC Curve
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, curve in results["roc_data"].items():
        ax.plot(curve["fpr"], curve["tpr"], linewidth=2, label=f"{name} (AUC = {curve['auc']:.4f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Baseline")
    ax.set_title("ROC Curve Comparison", fontsize=14, fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    p = graphs_dir / "roc_curve.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    saved["roc_curve"] = p

    # 3. Combined Precision-Recall Curve
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, curve in results["pr_data"].items():
        ax.plot(
            curve["recall"],
            curve["precision"],
            linewidth=2,
            label=f"{name} (PR-AUC = {curve['pr_auc']:.4f})",
        )
    ax.set_title("Precision-Recall Curve Comparison", fontsize=14, fontweight="bold")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(loc="best")
    fig.tight_layout()
    p = graphs_dir / "precision_recall_curve.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    saved["precision_recall_curve"] = p

    # 4. Model Metric Comparison Bar Chart
    comp_df = pd.DataFrame(results["comparison_rows"])
    metrics_to_plot = ["accuracy", "precision", "recall", "f1_score", "roc_auc", "pr_auc"]
    melted = comp_df.melt(
        id_vars="model_name", value_vars=metrics_to_plot, var_name="Metric", value_name="Score"
    )
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(data=melted, x="Metric", y="Score", hue="model_name", ax=ax)
    ax.set_ylim(0, 1.08)
    ax.set_title("Machine Learning Model Performance Comparison", fontsize=14, fontweight="bold")
    ax.set_xlabel("Evaluation Metric")
    ax.set_ylabel("Score")
    ax.legend(title="Model", loc="lower right")
    fig.tight_layout()
    p = graphs_dir / "model_comparison.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    saved["model_comparison"] = p

    # 5. Feature Importance (if supported by best model)
    if results["feature_importance"]:
        top_fi = pd.DataFrame(results["feature_importance"][:15])
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.barplot(data=top_fi, x="importance", y="feature", color="#2563eb", ax=ax)
        ax.set_title(f"Top 15 Feature Importances ({results['best_model_name']})", fontweight="bold")
        ax.set_xlabel("Importance Magnitude")
        ax.set_ylabel("Feature")
        fig.tight_layout()
        p = graphs_dir / "feature_importance.png"
        fig.savefig(p, dpi=300)
        plt.close(fig)
        saved["feature_importance"] = p

    logger.info("Saved %d evaluation charts in %s", len(saved), graphs_dir)
    return saved


def save_artifacts_and_results(
    results: Dict[str, Any],
    eda_graphs: Dict[str, Path],
    eval_graphs: Dict[str, Path],
    logger: logging.Logger,
) -> Path:
    """Persist joblib model artifacts, CSV/JSON/Excel metrics, and PDF report."""
    # 1. Save joblib model, preprocessing pipeline, and metadata
    fraud_model_path = MODELS_DIR / "fraud_model.pkl"
    prep_path = MODELS_DIR / "preprocessing_pipeline.pkl"
    meta_path = MODELS_DIR / "model_metadata.pkl"

    joblib.dump(results["best_model"], fraud_model_path)
    joblib.dump(results["preprocessing_pipeline"], prep_path)

    metadata = {
        "project_title": "Credit Card Fraud Detection Using Machine Learning",
        "feature_names": FEATURE_NAMES,
        "target_column": TARGET_COL,
        "best_model_name": results["best_model_name"],
        "classification_threshold": results["best_threshold"],
        "is_probability_calibrated": False,
        "score_description": (
            "Uncalibrated model fraud score (predict_proba[:, 1]) produced by a classifier trained "
            "with class-imbalance adjustment; represents relative fraud risk score rather than "
            "a calibrated real-world probability."
        ),
        "best_metrics": results["best_metrics"],
        "model_comparison": results["comparison_rows"],
        "classification_reports": results["classification_reports"],
        "feature_importance": results["feature_importance"],
        "dataset_stats": results["dataset_stats"],
        "imbalance_check": results["imbalance_check"],
        "sample_transactions": results["sample_transactions"],
        "train_size": results["train_size"],
        "test_size": results["test_size"],
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    joblib.dump(metadata, meta_path)

    # 2. Save CSV, JSON, and Excel evaluation results
    comp_df = pd.DataFrame(results["comparison_rows"])
    comp_csv_df = comp_df.drop(columns=["confusion_matrix"]).copy()
    comp_csv_df["tn"] = comp_df["confusion_matrix"].apply(lambda d: d["tn"])
    comp_csv_df["fp"] = comp_df["confusion_matrix"].apply(lambda d: d["fp"])
    comp_csv_df["fn"] = comp_df["confusion_matrix"].apply(lambda d: d["fn"])
    comp_csv_df["tp"] = comp_df["confusion_matrix"].apply(lambda d: d["tp"])
    comp_csv_df.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)

    cls_rep_df = pd.DataFrame(results["classification_reports"])
    cls_rep_df.to_csv(RESULTS_DIR / "classification_reports.csv", index=False)
    results["test_predictions_df"].to_csv(RESULTS_DIR / "prediction_results.csv", index=False)

    with open(RESULTS_DIR / "model_metrics.json", "w", encoding="utf-8") as fh:
        json.dump(
            {
                "best_model_name": results["best_model_name"],
                "classification_threshold": results["best_threshold"],
                "is_probability_calibrated": False,
                "model_comparison": results["comparison_rows"],
                "dataset_stats": results["dataset_stats"],
            },
            fh,
            indent=2,
        )

    with open(RESULTS_DIR / "best_model_metadata.json", "w", encoding="utf-8") as fh:
        json.dump(
            {k: v for k, v in metadata.items() if k != "sample_transactions"},
            fh,
            indent=2,
        )

    with pd.ExcelWriter(RESULTS_DIR / "model_evaluation.xlsx", engine="openpyxl") as writer:
        comp_csv_df.to_excel(writer, sheet_name="Model Comparison", index=False)
        cls_rep_df.to_excel(writer, sheet_name="Classification Reports", index=False)
        pd.DataFrame([results["dataset_stats"]]).to_excel(writer, sheet_name="Dataset Summary", index=False)

    # 3. Generate 25-Section Academic PDF Report
    pdf_path = REPORTS_DIR / "model_evaluation.pdf"
    generate_academic_pdf_report(metadata, eda_graphs, eval_graphs, pdf_path)

    logger.info("Saved model artifacts to %s and PDF report to %s", MODELS_DIR, pdf_path)
    return pdf_path


def generate_academic_pdf_report(
    metadata: Dict[str, Any],
    eda_graphs: Dict[str, Path],
    eval_graphs: Dict[str, Path],
    output_pdf: Path,
) -> None:
    """Build a structured 25-section academic project report PDF using actual results."""
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(output_pdf),
        pagesize=A4,
        rightMargin=0.65 * inch,
        leftMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "CapstoneTitle", parent=styles["Title"], fontSize=20, textColor=colors.HexColor("#0f172a"), spaceAfter=14
    )
    h1 = ParagraphStyle(
        "SectionH1", parent=styles["Heading2"], fontSize=13, textColor=colors.HexColor("#1d4ed8"), spaceBefore=10, spaceAfter=6
    )
    body = ParagraphStyle("Body", parent=styles["Normal"], fontSize=9.5, leading=13, spaceAfter=6)

    stats = metadata["dataset_stats"]
    best = metadata["best_metrics"]
    story: List[Any] = []

    def add_section(title: str, text: str) -> None:
        story.append(Paragraph(title, h1))
        story.append(Paragraph(text, body))

    # 1. Project Title
    story.append(Paragraph("Credit Card Fraud Detection Using Machine Learning", title_style))
    story.append(
        Paragraph(
            f"Academic Capstone Project Report | Generated: {metadata['trained_at_utc']} | "
            f"Selected Model: {metadata['best_model_name']}",
            body,
        )
    )
    story.append(Spacer(1, 8))

    # 2 - 15 Academic Sections
    add_section(
        "2. Abstract",
        "This project implements an end-to-end Machine Learning credit card fraud detection system "
        "trained on the Kaggle Credit Card Fraud Detection dataset. Four supervised classifiers—Logistic "
        "Regression, Decision Tree, Random Forest, and Gradient Boosting—are evaluated under strict "
        "leakage prevention with stratified splitting, training-only preprocessing, and class imbalance "
        f"handling. The selected model ({metadata['best_model_name']}) achieved a PR-AUC of "
        f"{best['pr_auc']:.4f}, F1 Score of {best['f1_score']:.4f}, Recall of {best['recall']:.4f}, "
        f"and Precision of {best['precision']:.4f} on the untouched test split.",
    )
    add_section(
        "3. Introduction",
        "Electronic payment growth has heightened exposure to unauthorized card transactions. Machine "
        "Learning systems detect subtle anomalies across transaction patterns faster than static rules.",
    )
    add_section(
        "4. Problem Statement",
        "Fraudulent transactions form a tiny fraction of total card activity, causing naive accuracy-driven "
        "classifiers to miss fraud. The problem is to accurately identify rare fraudulent transactions while "
        "minimizing false alarms and preventing data or target leakage.",
    )
    add_section(
        "5. Project Objectives",
        "1) Perform thorough EDA and duplicate cleaning; 2) Prevent preprocessing and target leakage; "
        "3) Compare Class Weights and SMOTE; 4) Evaluate four ML classifiers on imbalanced metrics; "
        "5) Persist the exact trained pipeline via Joblib; 6) Deploy a Flask + SQLite web dashboard.",
    )
    add_section(
        "6. Existing System",
        "Traditional rule-based systems rely on fixed thresholds (amount caps, geo-velocity checks) that "
        "adapt slowly to evolving fraud tactics and suffer high false-positive rates.",
    )
    add_section(
        "7. Proposed System",
        "A leakage-free scikit-learn and imbalanced-learn ML pipeline integrated with a Flask web application, "
        "SQLite persistence, single-transaction scoring, batch CSV screening, and Chart.js analytics.",
    )
    add_section(
        "8. Dataset Description",
        f"Source: Kaggle ULB Credit Card Fraud Detection dataset. Initial rows: {stats['initial_rows']:,}, "
        f"Columns: {stats['initial_columns']} (Time, V1–V28 PCA components, Amount, Class). Exact duplicates "
        f"removed before splitting: {stats['duplicates_removed']:,}. Cleaned rows: {stats['cleaned_rows']:,} "
        f"(Genuine: {stats['genuine_count']:,}, Fraudulent: {stats['fraud_count']:,}, Fraud Rate: {stats['fraud_percentage']:.4f}%).",
    )
    add_section(
        "9. Software and Hardware Requirements",
        "Software: Python 3.10+, Scikit-learn, Imbalanced-learn, Pandas, NumPy, Matplotlib, Seaborn, Flask, "
        "SQLite, Chart.js, Google Colab & Google Drive (ML training), VS Code on Windows (web app). "
        "Hardware: Standard laptop (8GB+ RAM) or Google Colab runtime.",
    )
    add_section(
        "10. System Architecture",
        "Data Ingestion -> Cleaning & Stratified Split -> Training-Only Imputation & StandardScaler -> "
        "Class Imbalance Handling (Class Weights / Train-only SMOTE) -> Model Training & Validation Threshold "
        "Tuning -> Untouched Test Evaluation -> Joblib Artifact Export -> Flask Inference + SQLite History.",
    )
    add_section(
        "11. Data Preprocessing",
        "Exact duplicate rows were removed prior to splitting. A scikit-learn Pipeline (median SimpleImputer + "
        "StandardScaler) was fitted strictly on the 80% training split and applied identically to validation, "
        "test, and Flask inference inputs using fixed feature ordering (Time, V1..V28, Amount).",
    )
    add_section(
        "12. Exploratory Data Analysis",
        f"Mean transaction amount overall: {stats['amount_mean']:.2f}; Genuine mean: {stats['genuine_amount_mean']:.2f}; "
        f"Fraudulent mean: {stats['fraud_amount_mean']:.2f}. Visual distributions and correlations are included below.",
    )
    add_section(
        "13. Machine Learning Algorithms",
        "Evaluated algorithms: Logistic Regression (balanced class weights), Decision Tree Classifier "
        "(depth-constrained, balanced), Random Forest Classifier (ensemble, balanced_subsample), and "
        "Gradient Boosting Classifier (trained with SMOTE applied strictly inside the training fold).",
    )
    add_section(
        "14. Model Comparison & 15. Evaluation Metrics",
        "Models were compared using Accuracy, Precision, Recall, F1 Score, ROC-AUC, and Precision-Recall AUC "
        "(PR-AUC). Because accuracy is inflated by majority-class dominance, model selection prioritizes PR-AUC, "
        "F1 Score, and Recall. Note: model output scores are uncalibrated relative risk scores, not true probabilities.",
    )

    # 16. Actual Results Table
    story.append(Paragraph("16. Actual Results (Untouched Test Set)", h1))
    table_data = [["Model", "Threshold", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]]
    for r in metadata["model_comparison"]:
        table_data.append(
            [
                r["model_name"],
                f"{r['threshold']:.2f}",
                f"{r['accuracy']:.4f}",
                f"{r['precision']:.4f}",
                f"{r['recall']:.4f}",
                f"{r['f1_score']:.4f}",
                f"{r['roc_auc']:.4f}",
                f"{r['pr_auc']:.4f}",
            ]
        )
    tbl = Table(table_data, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("ALIGN", (1, 1), (-1, -1), "CENTER"),
            ]
        )
    )
    story.append(tbl)
    story.append(Spacer(1, 10))

    # 17. Confusion Matrices & 18. Graphs
    story.append(Paragraph("17. Confusion Matrices & 18. Graphs and Visualizations", h1))
    for key in [
        "fraud_vs_genuine",
        "transaction_amount_distribution",
        "correlation_heatmap",
        "model_comparison",
        "roc_curve",
        "precision_recall_curve",
    ]:
        img_path = eda_graphs.get(key) or eval_graphs.get(key)
        if img_path and img_path.exists():
            story.append(RLImage(str(img_path), width=6.4 * inch, height=3.4 * inch, kind="proportional"))
            story.append(Spacer(1, 6))

    story.append(PageBreak())
    add_section(
        "19. Web Application Overview",
        "The Flask web application provides Home, Dashboard, Fraud Detection (single & batch CSV), "
        "Transaction History (SQLite search/sort/pagination), Model Performance, Fraud Analytics (Chart.js), "
        "and About pages.",
    )
    add_section(
        "20. Database Design",
        "SQLite database `transactions.db` stores prediction logs (`id`, `transaction_amount`, `predicted_class`, "
        "`prediction_label`, `fraud_score`, `source_type`, `created_at`) and batch job summaries using parameterized queries.",
    )
    add_section(
        "21. Testing",
        "Automated tests verify dataset schema checks, leakage-free pipeline persistence, consistent inference "
        "between saved artifacts and Flask endpoints, single/batch CSV validation, and SQLite persistence.",
    )
    add_section(
        "22. Limitations",
        "This academic system uses anonymized PCA features (V1-V28) from a historical European cardholder dataset, "
        "outputs uncalibrated model risk scores, and is NOT a production payment authorization engine.",
    )
    add_section(
        "23. Future Scope",
        "Probability calibration (isotonic/Platt scaling), real-time streaming ingestion (Kafka), drift monitoring, "
        "SHAP per-transaction explanations, and cost-sensitive thresholding.",
    )
    add_section(
        "24. Conclusion",
        f"The project successfully demonstrates end-to-end fraud detection with {metadata['best_model_name']} "
        f"achieving PR-AUC {best['pr_auc']:.4f} and F1 {best['f1_score']:.4f}, deployed via a cohesive Flask & SQLite system.",
    )
    add_section(
        "25. References",
        "1. Dal Pozzolo et al. (2015), Calibrating Probability with Undersampling for Unbalanced Classification, IEEE SSCI. "
        "2. Kaggle ULB Machine Learning Group Credit Card Fraud Detection Dataset. "
        "3. Chawla et al. (2002), SMOTE: Synthetic Minority Over-sampling Technique, JAIR. "
        "4. Scikit-learn & Imbalanced-learn Documentation.",
    )

    doc.build(story)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Credit Card Fraud Detection Models")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to Kaggle creditcard.csv",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ensure_directories()
    logger = setup_logging(REPORTS_DIR / "training_log.txt")

    try:
        df, dataset_stats = load_and_clean_dataset(args.dataset, logger)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    eda_graphs = generate_eda_graphs(df, GRAPHS_DIR, logger)
    results = train_and_evaluate(df, dataset_stats, logger)
    eval_graphs = generate_evaluation_graphs(results, GRAPHS_DIR, logger)
    save_artifacts_and_results(results, eda_graphs, eval_graphs, logger)
    logger.info("Training pipeline completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
