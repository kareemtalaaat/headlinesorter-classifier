"""Fixed settings for HeadlineSorter."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"
MODELS = ROOT / "models"

SEED = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.15
MODEL_NAME = "distilbert-base-uncased"

# the fine-tune settings, chosen to fit a small GPU or a patient CPU
MAX_LENGTH = 64
TRAIN_SUBSET = 2400      # rows of the training split used for the fine-tune
EPOCHS = 3
BATCH_SIZE = 16
LEARNING_RATE = 2e-5
