
from pathlib import Path
import sys
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from tqdm import tqdm

from preprocessing import create_dataloaders
from model import build_model


# ---------------- CONFIGURATION ----------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MANIFEST_PATH = PROJECT_ROOT / "outputs" / "dataset_manifest.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "medvision_resnet18.pth"
HISTORY_PATH = PROJECT_ROOT / "outputs" / "training_history.csv"

EPOCHS = 5
LEARNING_RATE = 0.001

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", DEVICE)


# ---------------- REPRODUCIBILITY ----------------

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)


# ---------------- DATA ----------------

train_loader, val_loader, test_loader = create_dataloaders(
    MANIFEST_PATH
)


# ---------------- MODEL ----------------

model = build_model(
    num_classes=2,
    freeze_backbone=True
)

model = model.to(DEVICE)


# ---------------- CLASS WEIGHTS ----------------

manifest = pd.read_csv(MANIFEST_PATH)

train_df = manifest[manifest["split"] == "train"]

normal_count = (train_df["label"] == "NORMAL").sum()
pneumonia_count = (train_df["label"] == "PNEUMONIA").sum()

total_count = normal_count + pneumonia_count

class_weights = torch.tensor(
    [
        total_count / (2 * normal_count),
        total_count / (2 * pneumonia_count)
    ],
    dtype=torch.float32
).to(DEVICE)

print("Class weights:", class_weights)


# ---------------- LOSS & OPTIMIZER ----------------

criterion = nn.CrossEntropyLoss(
    weight=class_weights
)

optimizer = torch.optim.Adam(
    model.fc.parameters(),
    lr=LEARNING_RATE
)


# ---------------- TRAINING ----------------

best_val_f1 = 0.0
history = []

for epoch in range(EPOCHS):

    print(f"\nEpoch {epoch + 1}/{EPOCHS}")

    model.train()

    running_loss = 0.0

    for images, labels in tqdm(train_loader):

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    train_loss = running_loss / len(train_loader)


    # ---------------- VALIDATION ----------------

    model.eval()

    val_loss_total = 0.0

    all_labels = []
    all_predictions = []

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            val_loss_total += loss.item()

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())

    val_loss = val_loss_total / len(val_loader)

    val_accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    val_precision = precision_score(
        all_labels,
        all_predictions,
        zero_division=0
    )

    val_recall = recall_score(
        all_labels,
        all_predictions,
        zero_division=0
    )

    val_f1 = f1_score(
        all_labels,
        all_predictions,
        zero_division=0
    )

    print(f"Train Loss: {train_loss:.4f}")
    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Validation Accuracy: {val_accuracy:.4f}")
    print(f"Validation Precision: {val_precision:.4f}")
    print(f"Validation Recall: {val_recall:.4f}")
    print(f"Validation F1: {val_f1:.4f}")


    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "val_accuracy": val_accuracy,
        "val_precision": val_precision,
        "val_recall": val_recall,
        "val_f1": val_f1
    })


    # Save best checkpoint based on validation F1
    if val_f1 > best_val_f1:

        best_val_f1 = val_f1

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "class_to_index": {
                    "NORMAL": 0,
                    "PNEUMONIA": 1
                },
                "image_size": 224,
                "best_val_f1": best_val_f1
            },
            MODEL_PATH
        )

        print("Best model checkpoint saved!")


# ---------------- SAVE HISTORY ----------------

pd.DataFrame(history).to_csv(
    HISTORY_PATH,
    index=False
)

print("\nTraining completed!")
print("Best validation F1:", best_val_f1)
print("Model saved at:", MODEL_PATH)
print("History saved at:", HISTORY_PATH)
