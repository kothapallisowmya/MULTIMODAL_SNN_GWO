
import os
import copy
import json
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from pathlib import Path
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from sklearn.metrics import accuracy_score, f1_score

from training.image_snn import SNNImageClassifier

# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "datasets" / "face"
CHECKPOINT_PATH = (
    BASE_DIR / "pretrained_models" /
    "emotion" / "emotion_snn_gwo.pth"
)

OUTPUT_DIR = BASE_DIR / "outputs" / "emotion_curve_training"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BATCH_SIZE = 16
EPOCHS = 20
VAL_FRACTION = 0.20
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ==========================================
# TRANSFORMS
# ==========================================

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5)
    )
])

# ==========================================
# LOAD CHECKPOINT PARAMETERS
# ==========================================

print("Loading Emotion checkpoint...")

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False
)

classes = checkpoint["classes"]

params = checkpoint["params"].copy()
learning_rate = params.pop("lr")
weight_decay = params.pop("weight_decay")

time_steps = checkpoint["time_steps"]

# ==========================================
# DATASET
# ==========================================

print("Loading Emotion dataset...")

dataset = datasets.ImageFolder(
    root=DATASET_DIR,
    transform=TRANSFORM
)

if dataset.classes != classes:
    raise ValueError("Emotion class mismatch!")

val_size = int(len(dataset) * VAL_FRACTION)
train_size = len(dataset) - val_size

train_dataset, val_dataset = random_split(
    dataset,
    [train_size, val_size],
    generator=torch.Generator().manual_seed(SEED)
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("Total images:", len(dataset))
print("Training images:", train_size)
print("Validation images:", val_size)
print("Classes:", classes)

# ==========================================
# MODEL
# ==========================================

model = SNNImageClassifier(
    num_classes=len(classes),
    time_steps=time_steps,
    **params
).to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate,
    weight_decay=weight_decay
)

# ==========================================
# TRAINING
# ==========================================

history = {
    "epoch": [],
    "train_loss": [],
    "train_accuracy": [],
    "val_loss": [],
    "val_accuracy": []
}

best_f1 = -1
best_state = None

print("\nStarting Emotion SNN training...")

for epoch in range(EPOCHS):

    model.train()

    train_loss = 0.0
    train_correct = 0
    train_total = 0

    for images, labels in train_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        train_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)

        train_correct += (
            predictions == labels
        ).sum().item()

        train_total += labels.size(0)

    model.eval()

    val_loss = 0.0
    val_correct = 0
    val_total = 0

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            val_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            val_correct += (
                predictions == labels
            ).sum().item()

            val_total += labels.size(0)

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(
                labels.cpu().numpy()
            )

    train_epoch_loss = train_loss / train_total
    train_epoch_acc = train_correct / train_total

    val_epoch_loss = val_loss / val_total
    val_epoch_acc = val_correct / val_total

    val_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    history["epoch"].append(epoch + 1)
    history["train_loss"].append(train_epoch_loss)
    history["train_accuracy"].append(train_epoch_acc)
    history["val_loss"].append(val_epoch_loss)
    history["val_accuracy"].append(val_epoch_acc)

    if val_f1 > best_f1:
        best_f1 = val_f1
        best_state = copy.deepcopy(
            model.state_dict()
        )

    print(
        f"Epoch {epoch+1}/{EPOCHS} | "
        f"Train Loss: {train_epoch_loss:.4f} | "
        f"Train Acc: {train_epoch_acc:.4f} | "
        f"Val Loss: {val_epoch_loss:.4f} | "
        f"Val Acc: {val_epoch_acc:.4f}"
    )

# ==========================================
# SAVE HISTORY AND MODEL
# ==========================================

history_df = pd.DataFrame(history)

history_df.to_csv(
    OUTPUT_DIR / "emotion_training_history.csv",
    index=False
)

if best_state is None:
    raise RuntimeError("Training failed!")

torch.save(
    {
        "model_type": "SNNImageClassifier",
        "state_dict": best_state,
        "classes": classes,
        "params": {
            **params,
            "lr": learning_rate,
            "weight_decay": weight_decay
        },
        "image_size": checkpoint["image_size"],
        "time_steps": time_steps
    },
    OUTPUT_DIR / "emotion_snn_gwo_curves.pth"
)

metrics = {
    "best_validation_macro_f1": best_f1,
    "epochs": EPOCHS,
    "training_samples": train_size,
    "validation_samples": val_size
}

with open(OUTPUT_DIR / "metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

print("\nEMOTION TRAINING COMPLETE!")
print("Best validation Macro F1:", best_f1)
print("Saved history:", OUTPUT_DIR)
