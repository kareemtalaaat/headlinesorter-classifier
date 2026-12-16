"""TF-IDF plus logistic regression baseline.

Fitted on the training split only, scored on validation, then scored once on the
test rows that the fine-tuned model also uses.

    python -m src.baseline
"""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score)
from sklearn.pipeline import Pipeline

from src import data
from src.config import MODELS, OUT, SEED
from src.data import LABEL, TEXT


def build() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("model", LogisticRegression(max_iter=2000, C=5.0, random_state=SEED)),
    ])


def scores(y_true, y_pred) -> dict:
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }


def main() -> None:
    OUT.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    df = data.load()
    train, val, test = data.split(df)

    pipe = build().fit(train[TEXT], train[LABEL])
    val_pred = pipe.predict(val[TEXT])
    val_scores = scores(val[LABEL], val_pred)
    print(f"\nvalidation: macro F1 {val_scores['macro_f1']:.4f} | "
          f"accuracy {val_scores['accuracy']:.4f}")

    test_pred = pipe.predict(test[TEXT])
    test_scores = scores(test[LABEL], test_pred)
    print(f"test (scored once): macro F1 {test_scores['macro_f1']:.4f} | "
          f"accuracy {test_scores['accuracy']:.4f}")
    print("\nclassification report on the test rows:")
    print(classification_report(test[LABEL], test_pred, digits=4))

    labels = sorted(df[LABEL].unique())
    matrix = confusion_matrix(test[LABEL], test_pred, labels=labels)
    pd.DataFrame(matrix, index=[f"true_{l}" for l in labels],
                 columns=[f"pred_{l}" for l in labels]).to_csv(
        OUT / "baseline_confusion_matrix.csv")

    proba = pipe.predict_proba(test[TEXT])
    confidence = proba.max(axis=1)
    errors = pd.DataFrame({
        "text": test[TEXT].to_numpy(),
        "true_label": test[LABEL].to_numpy(),
        "predicted_label": test_pred,
        "confidence": np.round(confidence, 4),
        "error_type": "",
    })
    errors = errors[errors["true_label"] != errors["predicted_label"]].copy()
    errors["error_type"] = np.where(
        errors["confidence"] >= 0.5, "confident_mistake", "low_confidence"
    )
    errors.sort_values("confidence", ascending=False).to_csv(
        OUT / "baseline_errors_to_review.csv", index=False)

    metrics = {
        "model": "tfidf_logistic_regression",
        "validation": val_scores,
        "test": test_scores,
        "n_train": int(len(train)), "n_val": int(len(val)), "n_test": int(len(test)),
        "labels": labels,
        "n_test_errors": int(len(errors)),
        "error_type_counts": errors["error_type"].value_counts().to_dict(),
        "confusion_matrix": matrix.tolist(),
    }
    (OUT / "baseline_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    joblib.dump(pipe, MODELS / "baseline_tfidf.joblib")
    print(f"\nerrors written: {len(errors)} to {OUT / 'baseline_errors_to_review.csv'}")


if __name__ == "__main__":
    main()
