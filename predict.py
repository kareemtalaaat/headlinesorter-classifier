"""Predict the topic of new headlines with the fine-tuned model.

    python predict.py "Central bank holds rates" "Lima United win again"

Requires the saved model folder produced by `python -m src.fine_tune`, which is
`models/distilbert` by default. If that folder does not exist, the script says so
and exits with a clear message instead of pretending to predict.
"""

from __future__ import annotations

import sys
from pathlib import Path

from src.config import MODELS

DEFAULT_HEADLINES = [
    "Central bank in Lagos holds interest rates steady",
    "Lima United extend unbeaten run to eight matches",
    "New language model cuts inference cost in half",
    "Health ministry reports rise in seasonal flu cases",
]


def main() -> int:
    headlines = sys.argv[1:] or DEFAULT_HEADLINES
    model_dir = Path(MODELS) / "distilbert"
    if not model_dir.exists():
        print(f"no fine-tuned model at {model_dir}.")
        print("Run `python -m src.fine_tune` on a machine with enough memory first.")
        print("The TF-IDF baseline is available instead: models/baseline_tfidf.joblib")
        return 1

    from transformers import pipeline

    classifier = pipeline("text-classification", model=str(model_dir),
                          tokenizer=str(model_dir), top_k=None)
    for headline in headlines:
        scores = sorted(classifier(headline)[0], key=lambda s: -s["score"])
        top = scores[0]
        print(f"{headline!r} -> {top['label']} ({top['score']:.3f})")
        print("   " + ", ".join(f"{s['label']}: {s['score']:.3f}" for s in scores))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
