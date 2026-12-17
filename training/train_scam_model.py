"""Offline training and evaluation script for TextSage Scam & Phishing Detection.

Loads datasets/combined_messages.csv, trains and evaluates both Logistic Regression
and Multinomial Naive Bayes pipelines with TF-IDF vectorization, selects the best
model based on held-out test F1-score (with ROC-AUC tie-breaker), and saves the
winning pipeline via joblib for Django runtime inference.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = BASE_DIR / "datasets" / "combined_messages.csv"
DATASET_SUMMARY_PATH = BASE_DIR / "datasets" / "dataset_summary.json"
MODELS_DIR = BASE_DIR / "analyzer" / "ml_models"
MODEL_OUTPUT_PATH = MODELS_DIR / "scam_classifier.joblib"
METADATA_OUTPUT_PATH = MODELS_DIR / "model_metadata.json"

RANDOM_STATE = 42

VECTORIZER_PARAMS = {
    "ngram_range": (1, 2),
    "lowercase": True,
    "stop_words": "english",
    "sublinear_tf": True,
    "min_df": 2,
    "max_features": 25000,
}


def build_candidate_classifiers() -> dict[str, object]:
    """Create candidate classifiers for side-by-side comparison."""
    return {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            alpha=0.5,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "multinomial_nb": MultinomialNB(alpha=0.5),
    }


def compute_cv_scores(
    classifiers: dict[str, object],
    X_train: pd.Series,
    y_train: pd.Series,
) -> dict[str, list[float]]:
    """Compute 5-fold stratified CV F1 scores, fitting TF-IDF strictly per fold."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scores: dict[str, list[float]] = {name: [] for name in classifiers}

    X_arr = X_train.to_numpy()
    y_arr = y_train.to_numpy()

    for fold_idx, (tr_idx, val_idx) in enumerate(cv.split(X_arr, y_arr), start=1):
        print(f"  Running CV fold {fold_idx}/5...", flush=True)
        vec = TfidfVectorizer(**VECTORIZER_PARAMS)
        X_tr_vec = vec.fit_transform(X_arr[tr_idx])
        X_val_vec = vec.transform(X_arr[val_idx])

        for name, clf in classifiers.items():
            fold_clf = clone(clf)
            fold_clf.fit(X_tr_vec, y_arr[tr_idx])
            val_pred = fold_clf.predict(X_val_vec)
            scores[name].append(float(f1_score(y_arr[val_idx], val_pred, zero_division=0)))

    return scores


def evaluate_on_test_split(
    name: str,
    classifier: object,
    cv_f1_scores: list[float],
    X_train_vec,
    y_train: pd.Series,
    X_test_vec,
    y_test: pd.Series,
    source_test: pd.Series,
    fitted_vectorizer: TfidfVectorizer,
) -> tuple[Pipeline, dict[str, object]]:
    """Fit classifier on vectorized train split and evaluate on held-out test split."""
    fitted_clf = clone(classifier)
    fitted_clf.fit(X_train_vec, y_train)

    y_pred = fitted_clf.predict(X_test_vec)
    y_prob = fitted_clf.predict_proba(X_test_vec)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    per_source_metrics: dict[str, dict[str, float | int]] = {}
    for source_name in sorted(source_test.unique()):
        mask = source_test == source_name
        per_source_metrics[source_name] = {
            "samples": int(mask.sum()),
            "accuracy": round(float(accuracy_score(y_test[mask], y_pred[mask])), 4),
            "precision": round(float(precision_score(y_test[mask], y_pred[mask], zero_division=0)), 4),
            "recall": round(float(recall_score(y_test[mask], y_pred[mask], zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_test[mask], y_pred[mask], zero_division=0)), 4),
        }

    pipeline = Pipeline(
        steps=[
            ("tfidf", fitted_vectorizer),
            ("classifier", fitted_clf),
        ]
    )

    metrics = {
        "model_name": name,
        "cv_5fold_f1_mean": round(float(np.mean(cv_f1_scores)), 4),
        "cv_5fold_f1_std": round(float(np.std(cv_f1_scores)), 4),
        "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "test_precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "test_recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "test_f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "test_roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
        "per_source_test_metrics": per_source_metrics,
        "classification_report": classification_report(
            y_test,
            y_pred,
            target_names=["legitimate", "suspicious"],
            output_dict=True,
        ),
    }
    return pipeline, metrics


def train_and_select_model() -> dict[str, object]:
    """Train candidate models, compare evaluation results, and save the winner."""
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Combined dataset not found at {DATASET_PATH}. Run training/prepare_dataset.py first."
        )

    df = pd.read_csv(DATASET_PATH, encoding="utf-8")
    df = df.dropna(subset=["text", "label", "source"]).copy()

    # Stratify by both dataset source and class label to keep SMS and email ratios aligned.
    stratify_key = df["source"].astype(str) + "_" + df["label"].astype(str)
    X_train, X_test, y_train, y_test, _, source_test = train_test_split(
        df["text"],
        df["label"].astype(int),
        df["source"],
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=stratify_key,
    )

    classifiers = build_candidate_classifiers()
    print("Computing 5-fold stratified cross-validation scores...")
    cv_scores = compute_cv_scores(classifiers, X_train, y_train)

    print("Fitting final TF-IDF vectorizer on training split...")
    full_vectorizer = TfidfVectorizer(**VECTORIZER_PARAMS)
    X_train_vec = full_vectorizer.fit_transform(X_train)
    X_test_vec = full_vectorizer.transform(X_test)

    results: dict[str, dict[str, object]] = {}
    fitted_pipelines: dict[str, Pipeline] = {}

    for name, clf in classifiers.items():
        print(f"\nEvaluating {name} on held-out test split...")
        fitted_pipeline, metrics = evaluate_on_test_split(
            name=name,
            classifier=clf,
            cv_f1_scores=cv_scores[name],
            X_train_vec=X_train_vec,
            y_train=y_train,
            X_test_vec=X_test_vec,
            y_test=y_test,
            source_test=source_test,
            fitted_vectorizer=full_vectorizer,
        )
        fitted_pipelines[name] = fitted_pipeline
        results[name] = metrics
        print(
            f"  5-fold CV F1: {metrics['cv_5fold_f1_mean']:.4f} (+/- {metrics['cv_5fold_f1_std']:.4f}) | "
            f"Test Acc: {metrics['test_accuracy']:.4f} | "
            f"Prec: {metrics['test_precision']:.4f} | "
            f"Rec: {metrics['test_recall']:.4f} | "
            f"F1: {metrics['test_f1_score']:.4f} | "
            f"ROC-AUC: {metrics['test_roc_auc']:.4f}"
        )

    # Select winner objectively by held-out test F1-score, then ROC-AUC.
    selected_name = max(
        results.keys(),
        key=lambda k: (results[k]["test_f1_score"], results[k]["test_roc_auc"]),
    )
    selected_pipeline = fitted_pipelines[selected_name]

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(selected_pipeline, MODEL_OUTPUT_PATH)

    dataset_summary = {}
    if DATASET_SUMMARY_PATH.exists():
        dataset_summary = json.loads(DATASET_SUMMARY_PATH.read_text(encoding="utf-8"))

    metadata = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "selected_model": selected_name,
        "selection_criterion": "Highest held-out test F1-score (with ROC-AUC tie-breaker)",
        "dataset": {
            "total_samples": int(len(df)),
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "sources": dataset_summary.get("sources", {}),
            "label_distribution": dataset_summary.get("label_distribution", {}),
        },
        "model_comparison": results,
        "model_file": str(MODEL_OUTPUT_PATH.relative_to(BASE_DIR)).replace("\\", "/"),
    }

    METADATA_OUTPUT_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"\nSelected model: {selected_name}")
    print(f"Saved model to: {MODEL_OUTPUT_PATH}")
    print(f"Saved metadata to: {METADATA_OUTPUT_PATH}")
    return metadata


if __name__ == "__main__":
    train_and_select_model()
