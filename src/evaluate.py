"""Compare candidate pipelines, select one using training-only CV, and save results."""

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate

from .preprocess import (
    CLASS_NAMES,
    DATA_PATH,
    RANDOM_STATE,
    split_dataset,
)
from .train import build_model_candidates


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
MODEL_PATH = MODEL_DIR / "best_model.joblib"
METRICS_PATH = RESULTS_DIR / "model_evaluation.json"
METADATA_PATH = MODEL_DIR / "model_metadata.json"
POSITIVE_CLASS = "Malignant"


def evaluate_and_save() -> dict:
    """Cross-validate candidates on training data and evaluate them on one test split."""
    X_train, X_test, y_train, y_test = split_dataset()
    candidates = build_model_candidates()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    malignant_f1 = make_scorer(f1_score, pos_label=POSITIVE_CLASS)
    scorers = {"malignant_f1": malignant_f1, "roc_auc": "roc_auc"}

    cv_results = {}
    test_results = {}
    fitted_models = {}
    for name, pipeline in candidates.items():
        cv_scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scorers,
            n_jobs=1,
            error_score="raise",
        )
        cv_results[name] = {
            "malignant_f1_mean": float(np.mean(cv_scores["test_malignant_f1"])),
            "malignant_f1_std": float(np.std(cv_scores["test_malignant_f1"])),
            "roc_auc_mean": float(np.mean(cv_scores["test_roc_auc"])),
        }

        pipeline.fit(X_train, y_train)
        fitted_models[name] = pipeline
        predicted = pipeline.predict(X_test)
        probabilities = pipeline.predict_proba(X_test)
        malignant_index = list(pipeline.classes_).index(POSITIVE_CLASS)
        malignant_probability = probabilities[:, malignant_index]
        y_test_positive = y_test.eq(POSITIVE_CLASS).astype(int)
        matrix = confusion_matrix(y_test, predicted, labels=list(CLASS_NAMES))
        test_results[name] = {
            "accuracy": float(accuracy_score(y_test, predicted)),
            "precision_malignant": float(precision_score(
                y_test, predicted, pos_label=POSITIVE_CLASS, zero_division=0
            )),
            "recall_malignant": float(recall_score(
                y_test, predicted, pos_label=POSITIVE_CLASS, zero_division=0
            )),
            "f1_malignant": float(f1_score(
                y_test, predicted, pos_label=POSITIVE_CLASS, zero_division=0
            )),
            "roc_auc": float(roc_auc_score(y_test_positive, malignant_probability)),
            "confusion_matrix": matrix.astype(int).tolist(),
            "roc_curve": {
                "false_positive_rate": None,
                "true_positive_rate": None,
            },
        }
        fpr, tpr, _ = roc_curve(y_test_positive, malignant_probability)
        test_results[name]["roc_curve"] = {
            "false_positive_rate": fpr.tolist(),
            "true_positive_rate": tpr.tolist(),
        }

    # Select by mean malignant F1 in training-only CV; use CV ROC-AUC as tie-breaker.
    selected_name = max(
        cv_results,
        key=lambda name: (
            cv_results[name]["malignant_f1_mean"],
            cv_results[name]["roc_auc_mean"],
        ),
    )
    selected_model = fitted_models[selected_name]

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(selected_model, MODEL_PATH)

    report = {
        "dataset": {
            "file": DATA_PATH.name,
            "rows": int(len(X_train) + len(X_test)),
            "input_features": int(X_train.shape[1]),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "split": "80/20 stratified holdout, random_state=42",
            "positive_class": POSITIVE_CLASS,
            "class_names": list(CLASS_NAMES),
        },
        "selection": {
            "selected_model": selected_name,
            "rule": "Highest mean malignant F1 across 5-fold CV on training rows; mean CV ROC-AUC breaks ties.",
        },
        "models": [
            {"name": name, **cv_results[name], **test_results[name]}
            for name in candidates
        ],
    }
    METRICS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    METADATA_PATH.write_text(json.dumps({
        "model_name": selected_name,
        "artifact": str(MODEL_PATH.relative_to(PROJECT_ROOT)),
        "target_column": "diagnosis",
        "positive_class": POSITIVE_CLASS,
        "class_names": list(CLASS_NAMES),
        "feature_names": list(X_train.columns),
        "dataset_rows": int(len(X_train) + len(X_test)),
        "training_rows": int(len(X_train)),
        "selection_rule": report["selection"]["rule"],
        "cv_malignant_f1_mean": cv_results[selected_name]["malignant_f1_mean"],
        "cv_roc_auc_mean": cv_results[selected_name]["roc_auc_mean"],
    }, indent=2), encoding="utf-8")

    _save_charts(report, test_results)
    return report


def _save_charts(report, test_results):
    """Save model comparison, selected confusion matrix, and ROC charts."""
    names = [item["name"] for item in report["models"]]
    metrics = ["accuracy", "precision_malignant", "recall_malignant", "f1_malignant"]
    labels = ["Accuracy", "Malignant precision", "Malignant recall", "Malignant F1"]
    values = [[test_results[name][metric] for metric in metrics] for name in names]
    x = np.arange(len(names))
    width = 0.19
    fig, ax = plt.subplots(figsize=(12, 6))
    for index, label in enumerate(labels):
        ax.bar(x + (index - 1.5) * width,
               [row[index] for row in values], width, label=label)
    ax.set_xticks(x, names, rotation=15, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score on held-out test split")
    ax.set_title("Model comparison")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "model_comparison.png", dpi=150)
    plt.close(fig)

    selected = report["selection"]["selected_model"]
    matrix = np.array(test_results[selected]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="RdPu", cbar=False,
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_title(f"{selected}: held-out confusion matrix")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6))
    for name in names:
        curve = test_results[name]["roc_curve"]
        ax.plot(curve["false_positive_rate"], curve["true_positive_rate"],
                label=f"{name} (AUC {test_results[name]['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves on the shared held-out test split")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "roc_curves.png", dpi=150)
    plt.close(fig)


def main():
    report = evaluate_and_save()
    print(f"Selected model: {report['selection']['selected_model']}")
    print(report["selection"]["rule"])
    print("Actual held-out test metrics:")
    for item in report["models"]:
        print(
            f"- {item['name']}: accuracy={item['accuracy']:.3f}, "
            f"precision={item['precision_malignant']:.3f}, "
            f"recall={item['recall_malignant']:.3f}, "
            f"F1={item['f1_malignant']:.3f}, ROC-AUC={item['roc_auc']:.3f}"
        )
    print(f"Saved model: {MODEL_PATH}")
    print(f"Saved metrics: {METRICS_PATH}")


if __name__ == "__main__":
    main()
