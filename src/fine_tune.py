"""Fine-tune distilbert-base-uncased on the headlines with the Hugging Face Trainer.

This script is complete and is the one the brief asks for: AutoTokenizer for the
same checkpoint, truncation, dynamic padding with DataCollatorWithPadding,
id2label and label2id built from the dataset's own label names, macro F1 and
accuracy evaluated at the end of every epoch, the best checkpoint by validation
macro F1 kept, one final test evaluation on the same rows the baseline used, and
the misclassified test headlines written to outputs/errors_to_review.csv.

    python -m src.fine_tune                 # needs torch + transformers + ~4 GB RAM
    python -m src.fine_tune --plan-only     # prints the plan and the memory budget, no training

It has NOT been run in the environment where this repository was assembled: that
machine has one CPU core, 1 GB of RAM and no GPU. See README.md section 6 for the
arithmetic and for the exact command to run it on a machine that can.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from src import data
from src.config import (BATCH_SIZE, EPOCHS, LEARNING_RATE, MAX_LENGTH, MODEL_NAME,
                        MODELS, OUT, SEED, TRAIN_SUBSET)
from src.data import LABEL, TEXT

PARAMS_MILLIONS = 66.0  # distilbert-base-uncased


def plan() -> dict:
    """What the run would cost, in the numbers that decide whether it can run."""
    weights_mb = PARAMS_MILLIONS * 1e6 * 4 / 1e6          # fp32 weights
    adam_mb = 2 * weights_mb                               # two moments
    grads_mb = weights_mb
    return {
        "model": MODEL_NAME,
        "train_rows_used": TRAIN_SUBSET,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "max_length": MAX_LENGTH,
        "learning_rate": LEARNING_RATE,
        "weights_mb": round(weights_mb),
        "gradients_mb": round(grads_mb),
        "adam_state_mb": round(adam_mb),
        "minimum_optimiser_memory_mb": round(weights_mb + grads_mb + adam_mb),
        "note": "activations and the tokenised batches come on top of this figure",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()

    OUT.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    info = plan()
    print(json.dumps(info, indent=2))
    (OUT / "fine_tune_plan.json").write_text(json.dumps(info, indent=2) + "\n")
    if args.plan_only:
        return

    import torch
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              DataCollatorWithPadding, Trainer, TrainingArguments)
    from sklearn.metrics import accuracy_score, f1_score

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    df = data.load()
    train, val, test = data.split(df)
    labels = sorted(df[LABEL].unique())
    label2id = {label: i for i, label in enumerate(labels)}
    id2label = {i: label for label, i in label2id.items()}

    # a fixed subset of the training split, so the run is reproducible and short
    train = train.sample(n=min(TRAIN_SUBSET, len(train)), random_state=SEED).reset_index(drop=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def encode(frame: pd.DataFrame):
        from datasets import Dataset

        ds = Dataset.from_pandas(
            pd.DataFrame({TEXT: frame[TEXT].tolist(),
                          "labels": [label2id[l] for l in frame[LABEL]]})
        )
        return ds.map(lambda b: tokenizer(b[TEXT], truncation=True, max_length=MAX_LENGTH),
                      batched=True)

    train_ds, val_ds, test_ds = encode(train), encode(val), encode(test)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(labels), id2label=id2label, label2id=label2id
    )

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            "macro_f1": float(f1_score(labels, preds, average="macro")),
            "accuracy": float(accuracy_score(labels, preds)),
        }

    args = TrainingArguments(
        output_dir=str(MODELS / "distilbert"),
        learning_rate=LEARNING_RATE,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        num_train_epochs=EPOCHS,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=1,
        seed=SEED,
        logging_steps=50,
        report_to=[],
    )
    trainer = Trainer(
        model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
        data_collator=collator, compute_metrics=compute_metrics,
    )
    trainer.train()
    trainer.save_model(str(MODELS / "distilbert"))
    tokenizer.save_pretrained(str(MODELS / "distilbert"))

    # the test set, once
    predictions = trainer.predict(test_ds)
    logits = predictions.predictions
    probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()
    pred_ids = probs.argmax(axis=1)
    pred_labels = [id2label[int(i)] for i in pred_ids]
    confidence = probs.max(axis=1)

    from sklearn.metrics import classification_report, confusion_matrix

    print(classification_report(test[LABEL], pred_labels, digits=4))
    matrix = confusion_matrix(test[LABEL], pred_labels, labels=labels)
    pd.DataFrame(matrix, index=[f"true_{l}" for l in labels],
                 columns=[f"pred_{l}" for l in labels]).to_csv(
        OUT / "distilbert_confusion_matrix.csv")

    errors = pd.DataFrame({
        "text": test[TEXT].to_numpy(),
        "true_label": test[LABEL].to_numpy(),
        "predicted_label": pred_labels,
        "confidence": np.round(confidence, 4),
        "error_type": "",
    })
    errors = errors[errors["true_label"] != errors["predicted_label"]].copy()
    # error types: a confident wrong answer, a low-confidence answer, or a
    # confusion between two topics that share vocabulary (Business/Technology)
    overlapping = {"Business", "Technology"}
    errors["error_type"] = np.where(
        errors["confidence"] >= 0.5, "confident_mistake", "low_confidence"
    )
    both_overlap = errors.apply(
        lambda r: {r["true_label"], r["predicted_label"]} <= overlapping, axis=1)
    errors.loc[both_overlap, "error_type"] = "overlapping_topics"
    errors.sort_values("confidence", ascending=False).to_csv(
        OUT / "errors_to_review.csv", index=False, encoding="utf-8")

    metrics = {
        "model": MODEL_NAME,
        "train_rows_used": int(len(train)),
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "max_length": MAX_LENGTH,
        "learning_rate": LEARNING_RATE,
        "test": {
            "macro_f1": float(f1_score(test[LABEL], pred_labels, average="macro")),
            "accuracy": float(accuracy_score(test[LABEL], pred_labels)),
        },
        "error_type_counts": errors["error_type"].value_counts().to_dict(),
        "n_test_errors": int(len(errors)),
        "confusion_matrix": matrix.tolist(),
    }
    (OUT / "distilbert_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
