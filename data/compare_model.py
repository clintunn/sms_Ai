"""
Train and compare multiple classifiers on the same TF-IDF features.
Writes a detailed report to model/model_comparison_report.txt, including
train-set metrics, test-set metrics, and generalization gaps (train − test)
to help spot overfitting on the held-out split.

Run from the project root (ai-service/), not from inside data/:
    python data/compare_model.py
"""
from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC


DATA_PATH = "data/cleaned_dataset.csv"
REPORT_PATH = "model/model_comparison_report.txt"
TEST_SIZE = 0.2
RANDOM_STATE = 42
VECTORIZER_KWARGS = {"stop_words": "english", "max_features": 5000}


def _positive_class_scores(model: Any, X_test: Any) -> Any | None:
    """Scores for ROC-AUC / AP (binary, positive class = label 1)."""
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_test)
        if proba.ndim == 2 and proba.shape[1] >= 2:
            return proba[:, 1]
        return None
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X_test)
        if scores.ndim == 1:
            return scores
        if scores.ndim == 2 and scores.shape[1] >= 2:
            return scores[:, 1]
        return scores
    return None


def _safe_roc_auc(y_true: Any, y_score: Any | None) -> float | None:
    if y_score is None:
        return None
    try:
        return float(roc_auc_score(y_true, y_score))
    except ValueError:
        return None


def _safe_avg_precision(y_true: Any, y_score: Any | None) -> float | None:
    if y_score is None:
        return None
    try:
        return float(average_precision_score(y_true, y_score))
    except ValueError:
        return None


def _format_confusion_matrix(cm: Any, labels: tuple[int, ...]) -> str:
    lines = ["Confusion matrix (rows = true label, columns = predicted label):"]
    header = "          " + "  ".join(f"pred_{p}" for p in labels)
    lines.append(header)
    for true_label, row in zip(labels, cm, strict=True):
        lines.append(f"true_{true_label}  " + "  ".join(str(x) for x in row))
    return "\n".join(lines)


def build_models() -> dict[str, Any]:
    return {
        "Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=RANDOM_STATE
        ),
        "Linear SVM": LinearSVC(dual="auto", random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "KNN": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
    }


def evaluate_one(
    name: str,
    model: Any,
    X_train: Any,
    X_test: Any,
    y_train: Any,
    y_test: Any,
    label_order: list[int],
    target_names: list[str],
    lines: list[str],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    fit_s = time.perf_counter() - t0

    y_pred_train = model.predict(X_train)
    y_score_train = _positive_class_scores(model, X_train)
    train_report_dict = classification_report(
        y_train,
        y_pred_train,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )
    train_acc = accuracy_score(y_train, y_pred_train)
    train_bal_acc = balanced_accuracy_score(y_train, y_pred_train)
    train_roc = _safe_roc_auc(y_train, y_score_train)
    train_ap = _safe_avg_precision(y_train, y_score_train)
    train_macro_f1 = train_report_dict.get("macro avg", {}).get("f1-score")
    train_weighted_f1 = train_report_dict.get("weighted avg", {}).get("f1-score")

    y_pred = model.predict(X_test)
    y_score = _positive_class_scores(model, X_test)

    acc = accuracy_score(y_test, y_pred)
    bal_acc = balanced_accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred, labels=label_order)
    report = classification_report(
        y_test, y_pred, target_names=target_names, digits=4, zero_division=0
    )
    report_dict = classification_report(
        y_test, y_pred, target_names=target_names, output_dict=True, zero_division=0
    )

    roc = _safe_roc_auc(y_test, y_score)
    ap = _safe_avg_precision(y_test, y_score)
    macro_f1 = report_dict.get("macro avg", {}).get("f1-score")
    weighted_f1 = report_dict.get("weighted avg", {}).get("f1-score")

    gap_acc = train_acc - acc
    gap_bal_acc = train_bal_acc - bal_acc
    gap_macro_f1 = (
        float(train_macro_f1) - float(macro_f1)
        if train_macro_f1 is not None and macro_f1 is not None
        else None
    )
    gap_weighted_f1 = (
        float(train_weighted_f1) - float(weighted_f1)
        if train_weighted_f1 is not None and weighted_f1 is not None
        else None
    )
    gap_roc = (
        train_roc - roc if train_roc is not None and roc is not None else None
    )
    gap_ap = train_ap - ap if train_ap is not None and ap is not None else None

    lines.append(f"MODEL: {name}")
    lines.append("=" * 72)
    lines.append(f"Estimator: {model!r}")
    lines.append(f"Fit time (s): {fit_s:.4f}")
    lines.append("")
    lines.append("Train-set metrics")
    lines.append(f"  Accuracy:           {train_acc:.6f}")
    lines.append(f"  Balanced accuracy:  {train_bal_acc:.6f}")
    lines.append(
        f"  ROC-AUC (class 1):  {train_roc:.6f}"
        if train_roc is not None
        else "  ROC-AUC (class 1):  n/a"
    )
    lines.append(
        f"  Avg precision (1): {train_ap:.6f}"
        if train_ap is not None
        else "  Avg precision (1): n/a"
    )
    lines.append(
        f"  Macro F1:           {train_macro_f1:.6f}"
        if train_macro_f1 is not None
        else "  Macro F1:           n/a"
    )
    lines.append(
        f"  Weighted F1:        {train_weighted_f1:.6f}"
        if train_weighted_f1 is not None
        else "  Weighted F1:        n/a"
    )
    lines.append("")
    lines.append("Test-set metrics")
    lines.append(f"  Accuracy:           {acc:.6f}")
    lines.append(f"  Balanced accuracy:  {bal_acc:.6f}")
    lines.append(
        f"  ROC-AUC (class 1):  {roc:.6f}" if roc is not None else "  ROC-AUC (class 1):  n/a"
    )
    lines.append(
        f"  Avg precision (1): {ap:.6f}" if ap is not None else "  Avg precision (1): n/a"
    )
    lines.append(
        f"  Macro F1:           {macro_f1:.6f}"
        if macro_f1 is not None
        else "  Macro F1:           n/a"
    )
    lines.append(
        f"  Weighted F1:        {weighted_f1:.6f}"
        if weighted_f1 is not None
        else "  Weighted F1:        n/a"
    )
    lines.append("")
    lines.append("Generalization gap (train − test)")
    lines.append(f"  Accuracy:           {gap_acc:+.6f}")
    lines.append(f"  Balanced accuracy:  {gap_bal_acc:+.6f}")
    lines.append(
        f"  ROC-AUC (class 1):  {gap_roc:+.6f}" if gap_roc is not None else "  ROC-AUC (class 1):  n/a"
    )
    lines.append(
        f"  Avg precision (1): {gap_ap:+.6f}" if gap_ap is not None else "  Avg precision (1): n/a"
    )
    lines.append(
        f"  Macro F1:           {gap_macro_f1:+.6f}"
        if gap_macro_f1 is not None
        else "  Macro F1:           n/a"
    )
    lines.append(
        f"  Weighted F1:        {gap_weighted_f1:+.6f}"
        if gap_weighted_f1 is not None
        else "  Weighted F1:        n/a"
    )
    lines.append("")
    lines.append("Classification report (test set)")
    lines.append(report)
    lines.append("")
    lines.append(_format_confusion_matrix(cm, tuple(label_order)))
    lines.append("")

    return {
        "name": name,
        "train_accuracy": train_acc,
        "train_balanced_accuracy": train_bal_acc,
        "train_macro_f1": train_macro_f1,
        "train_weighted_f1": train_weighted_f1,
        "train_roc_auc": train_roc,
        "train_avg_precision": train_ap,
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "roc_auc": roc,
        "avg_precision": ap,
        "gap_accuracy": gap_acc,
        "gap_balanced_accuracy": gap_bal_acc,
        "gap_macro_f1": gap_macro_f1,
        "gap_weighted_f1": gap_weighted_f1,
        "gap_roc_auc": gap_roc,
        "gap_avg_precision": gap_ap,
        "fit_time_s": fit_s,
    }


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    X = df["text"]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    vectorizer = TfidfVectorizer(**VECTORIZER_KWARGS)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    label_order = sorted(int(x) for x in y.unique())
    target_names = ["safe (0)", "phishing (1)"]
    lines: list[str] = [
        "Multi-model evaluation report",
        "=" * 72,
        f"Generated (UTC): {datetime.now(timezone.utc).isoformat()}",
        f"Data file: {DATA_PATH}",
        f"Rows in dataset: {len(df)}",
        f"Train size: {len(y_train)}  Test size: {len(y_test)}",
        f"Split: test_size={TEST_SIZE}, stratify=y, random_state={RANDOM_STATE}",
        f"Vectorizer kwargs: {VECTORIZER_KWARGS!r}",
        "",
        "Interpretation: larger positive generalization gaps (train − test) on this single split",
        "often indicate more overfitting; this is descriptive only, not a formal test.",
        "",
    ]

    summaries: list[dict[str, Any]] = []
    for name, model in build_models().items():
        print(f"Training {name}...")
        summaries.append(
            evaluate_one(
                name,
                clone(model),
                X_train_tfidf,
                X_test_tfidf,
                y_train,
                y_test,
                label_order,
                target_names,
                lines,
            )
        )

    lines.append("")
    lines.append("SUMMARY (sorted by test accuracy, descending)")
    lines.append("=" * 120)
    summaries.sort(key=lambda r: r["accuracy"], reverse=True)
    hdr = (
        f"{'Model':<22} {'TrAcc':>8} {'TeAcc':>8} {'AccGap':>8} "
        f"{'BalAcc':>8} {'ROC-AUC':>8} {'MacroF1':>8} {'MF1Gap':>8} {'Fit(s)':>8}"
    )
    lines.append(hdr)
    lines.append("-" * 120)
    for r in summaries:
        roc_s = f"{r['roc_auc']:.4f}" if r["roc_auc"] is not None else "n/a"
        mf1 = f"{r['macro_f1']:.4f}" if r["macro_f1"] is not None else "n/a"
        gmf = (
            f"{r['gap_macro_f1']:+.4f}"
            if r["gap_macro_f1"] is not None
            else "n/a"
        )
        lines.append(
            f"{r['name']:<22} {r['train_accuracy']:>8.4f} {r['accuracy']:>8.4f} "
            f"{r['gap_accuracy']:>+8.4f} {r['balanced_accuracy']:>8.4f} {roc_s:>8} "
            f"{mf1:>8} {gmf:>8} {r['fit_time_s']:>8.3f}"
        )

    lines.append("")
    lines.append("SUMMARY (sorted by macro F1, descending)")
    lines.append("=" * 72)

    def macro_key(x: dict[str, Any]) -> float:
        v = x["macro_f1"]
        return float(v) if v is not None else -1.0

    by_f1 = sorted(summaries, key=macro_key, reverse=True)
    for r in by_f1:
        mf1 = f"{r['macro_f1']:.6f}" if r["macro_f1"] is not None else "n/a"
        gap_m = (
            f"{r['gap_macro_f1']:+.6f}"
            if r["gap_macro_f1"] is not None
            else "n/a"
        )
        lines.append(
            f"  {r['name']}: macro F1 = {mf1}, acc gap = {r['gap_accuracy']:+.6f}, "
            f"macro F1 gap = {gap_m}"
        )

    lines.append("")
    lines.append("SUMMARY (sorted by accuracy gap train−test, ascending; smaller gap → less spread)")
    lines.append("=" * 72)
    by_gap = sorted(summaries, key=lambda r: r["gap_accuracy"])
    for r in by_gap:
        lines.append(
            f"  {r['name']}: acc gap = {r['gap_accuracy']:+.6f}, "
            f"train acc = {r['train_accuracy']:.6f}, test acc = {r['accuracy']:.6f}"
        )

    Path("model").mkdir(parents=True, exist_ok=True)
    Path(REPORT_PATH).write_text("\n".join(lines), encoding="utf-8")

    print(f"\nReport written to {REPORT_PATH}")
    print("Best accuracy:", summaries[0]["name"], f"{summaries[0]['accuracy']:.6f}")


if __name__ == "__main__":
    main()
    # Save each trained model and its vectorizer after report generation.

    import joblib

    # Re-read the data and preprocessing to get X_train/X_test/y_train/y_test, label_order, etc.
    import pandas as pd

    df = pd.read_csv(DATA_PATH)
    X = df["text"].astype(str)
    y = df["label"].astype(int)
    label_order = sorted(y.unique())
    target_names = [f"safe ({label_order[0]})", f"phishing ({label_order[1]})"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    vectorizer = TfidfVectorizer(**VECTORIZER_KWARGS)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    models = build_models()
    Path("model").mkdir(parents=True, exist_ok=True)
    # Save the vectorizer (same for all models)
    joblib.dump(vectorizer, "model/vectorizer.pkl")

    trained_models = {}

    for name, unfit_model in models.items():
        model = clone(unfit_model)
        model.fit(X_train_tfidf, y_train)
        model_path = f"model/model_{name.lower().replace(' ', '_')}.pkl"
        joblib.dump(model, model_path)
        print(f"Saved {name} to {model_path}")
        trained_models[name] = model

    print("All models and the vectorizer have been saved in the 'model/' directory.")