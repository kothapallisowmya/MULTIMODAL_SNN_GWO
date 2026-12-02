
import torch
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json

from training.posture_snn import SNNPostureClassifier

# ---------------- CONFIGURATION ----------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "datasets" / "posture"

CHECKPOINT_PATH = (
    BASE_DIR / "pretrained_models" /
    "posture" / "posture_snn_gwo.pth"
)
OUTPUT_DIR = BASE_DIR / "evaluation" / "posture_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BATCH_SIZE = 16
TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5)
    )
])
# ---------------- LOAD CHECKPOINT ----------------

print("\nLoading Emotion SNN checkpoint...")

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False
)

classes = checkpoint["classes"]

params = checkpoint["params"].copy()
params.pop("lr", None)
params.pop("weight_decay", None)

model = SNNPostureClassifier(
    num_classes=len(classes),
    **params
)
model.load_state_dict(checkpoint["state_dict"])
model.to(DEVICE)
model.eval()

print("Emotion SNN loaded successfully!")
print("Classes:", classes)


# ---------------- LOAD DATASET ----------------

print("\nLoading Emotion dataset...")

dataset = datasets.ImageFolder(
    root=DATASET_DIR,
    transform=TRANSFORM
)

if dataset.classes != classes:
    raise ValueError(
        f"Class mismatch! Dataset: {dataset.classes}, "
        f"Checkpoint: {classes}"
    )

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("Total images:", len(dataset))
print("Dataset classes:", dataset.classes)


# ---------------- MODEL EVALUATION ----------------

print("\nEvaluating Emotion SNN...")

y_true = []
y_pred = []

with torch.no_grad():

    for images, labels in loader:

        images = images.to(DEVICE)

        outputs = model(images)

        predictions = torch.argmax(
            outputs, dim=1
        )

        y_true.extend(labels.numpy())
        y_pred.extend(predictions.cpu().numpy())


# ---------------- METRICS ----------------

accuracy = accuracy_score(y_true, y_pred)

precision = precision_score(
    y_true, y_pred,
    average="macro",
    zero_division=0
)

recall = recall_score(
    y_true, y_pred,
    average="macro",
    zero_division=0
)

f1 = f1_score(
    y_true, y_pred,
    average="macro",
    zero_division=0
)

print("\n========== EMOTION RESULTS ==========")

print(f"Accuracy  : {accuracy * 100:.2f}%")
print(f"Precision : {precision * 100:.2f}%")
print(f"Recall    : {recall * 100:.2f}%")
print(f"F1 Score  : {f1 * 100:.2f}%")

print("\nClassification Report:\n")

report = classification_report(
    y_true,
    y_pred,
    labels=list(range(len(classes))),
    target_names=classes,
    zero_division=0
)

print(report)


# ---------------- CONFUSION MATRIX ----------------

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(len(classes)))
)

plt.figure(figsize=(10, 8))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=classes,
    yticklabels=classes
)

plt.title("Posture SNN - Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "emotion_confusion_matrix.png",
    dpi=300
)

plt.close()


# ---------------- SAVE RESULTS ----------------

results = {
    "model": "Posture SNN + GWO",
    "total_images": len(dataset),
    "classes": classes,
    "accuracy": float(accuracy),
    "macro_precision": float(precision),
    "macro_recall": float(recall),
    "macro_f1_score": float(f1)
}

with open(
    OUTPUT_DIR / "emotion_metrics.json",
    "w"
) as file:

    json.dump(results, file, indent=4)

with open(
    OUTPUT_DIR / "emotion_classification_report.txt",
    "w"
) as file:

    file.write(report)


print("\nEvaluation completed successfully!")

print("Results saved in:", OUTPUT_DIR)
print("Confusion matrix saved.")
print("Metrics JSON saved.")
print("Classification report saved.")
