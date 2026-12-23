"""Predict the topic of new headlines. python predict.py "Airline pilots vote to strike over rota changes" Uses the fine-tuned model in models/distilbert when it exists, and the TF-IDF baseline in models/baseline_tfidf.joblib otherwise, so the script always answers. Every default headline below is checked against data/headlines.csv at start-up, so a default can never be a training row."""

from __future__ import annotations

import sys
from pathlib import Path

from src.config import DATA, MODELS

DEFAULT_HEADLINES = [
    "Central bank raises interest rates for the third time this year",
    "Striker scores twice as United win the cup final",
    "New chip promises faster AI training at a lower cost",
    "Measles cases double in the north, health officials say",
    "Ceasefire talks resume after a week of border clashes",
]


def defaults_are_new() -> bool:
    """Check that no default headline is a training row."""
    import pandas as pd

    data_file = Path(DATA) / "headlines.csv"
    if not data_file.exists():
        return True
    seen = set(pd.read_csv(data_file)["Headline"].astype(str))
    return not any(headline in seen for headline in DEFAULT_HEADLINES)


def baseline_scores(headlines: list[str]) -> None:
    """Score with the TF-IDF baseline that ships with the repository."""
    import joblib

    model = joblib.load(Path(MODELS) / "baseline_tfidf.joblib")
    labels = list(model.classes_)
    for headline in headlines:
        probabilities = model.predict_proba([headline])[0]
        ranked = sorted(zip(labels, probabilities), key=lambda pair: -pair[1])
        print(f"{headline!r} -> {ranked[0][0]} ({ranked[0][1]:.3f}) [tf-idf baseline]")
        print("   " + ", ".join(f"{label}: {score:.3f}" for label, score in ranked))


def transformer_scores(headlines: list[str]) -> None:
    """Score with the fine-tuned transformer."""
    from transformers import pipeline

    model_dir = Path(MODELS) / "distilbert"
    classifier = pipeline("text-classification", model=str(model_dir),
                          tokenizer=str(model_dir), top_k=None)
    for headline in headlines:
        scores = sorted(classifier(headline)[0], key=lambda s: -s["score"])
        print(f"{headline!r} -> {scores[0]['label']} ({scores[0]['score']:.3f}) [fine-tuned]")
        print("   " + ", ".join(f"{s['label']}: {s['score']:.3f}" for s in scores))


def main() -> int:
    if not defaults_are_new():
        print("a default headline appears in the training data; refusing to score it.")
        return 1
    headlines = sys.argv[1:] or DEFAULT_HEADLINES
    model_dir = Path(MODELS) / "distilbert"
    if model_dir.exists():
        transformer_scores(headlines)
    elif (Path(MODELS) / "baseline_tfidf.joblib").exists():
        print("no fine-tuned model in models/distilbert, so these are TF-IDF baseline scores")
        baseline_scores(headlines)
    else:
        print("no model found: run `python -m src.baseline` or `python -m src.fine_tune` first.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
