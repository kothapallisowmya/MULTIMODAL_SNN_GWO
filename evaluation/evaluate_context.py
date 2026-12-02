
import os
import json
import torch
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from training.context_snn import ContextSNNClassifier



# ==========================================
# 1. PATHS AND SETTINGS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "datasets/context/context_clean.csv"
MODEL_PATH = BASE_DIR / "outputs/context_gwo/context_snn_gwo.pth"
VECTORIZER_PATH = BASE_DIR / "outputs/context_gwo/tfidf_vectorizer.joblib"
ENCODER_PATH = BASE_DIR / "outputs/context_gwo/label_encoder.joblib"

OUTPUT_DIR = BASE_DIR / "evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
BATCH_SIZE = 64

DEVICE = torch.device("cpu")


# ==========================================
# 2. LOAD DATASET
# ==========================================

print("\nLoading Context Dataset...")

df = pd.read_csv(DATA_PATH)

df = df.dropna(subset=["posts", "predicted"]).copy()

df["posts"] = df["posts"].astype(str).str.strip()

df = df[df["posts"] != ""]

texts = df["posts"].tolist()
labels = df["predicted"].tolist()

print("Total samples:", len(texts))


# ==========================================
# 3. LOAD ENCODER AND MODEL ARTIFACTS
# ==========================================

print("\nLoading saved artifacts...")

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=False
)

vectorizer = joblib.load(VECTORIZER_PATH)
encoder = joblib.load(ENCODER_PATH)

classes = checkpoint["classes"]

encoded_labels = encoder.transform(labels)

print("Classes:", classes)


# ==========================================
# 4. RECREATE VALIDATION SPLIT
# ==========================================

print("\nCreating validation split...")

x_train_text, x_val_text, y_train, y_val = train_test_split(
    texts,
    encoded_labels,
    test_size=0.20,
    random_state=SEED,
    stratify=encoded_labels
)
print("Training samples:", len(x_train_text))
print("Validation samples:", len(x_val_text))


# ==========================================
# 5. TF-IDF TRANSFORMATION
# ==========================================

print("\nTransforming validation text...")

x_val = vectorizer.transform(x_val_text).toarray()

x_val = torch.tensor(
    x_val,
    dtype=torch.float32
)

y_val = np.array(y_val)


# ==========================================
# 6. LOAD TRAINED SNN MODEL
# ==========================================

print("\nLoading trained Context SNN...")

params = checkpoint["params"]

model = ContextSNNClassifier(
    input_dim=x_val.shape[1],
    num_classes=len(classes),
    hidden_size=params["hidden_size"],
    beta=params["beta"],
    threshold=params["threshold"],
    dropout=params["dropout"],
    time_steps=checkpoint.get("time_steps", 5)
)

model.load_state_dict(checkpoint["state_dict"])

model.to(DEVICE)
model.eval()

print("Model loaded successfully!")


# ==========================================
# 7. VALIDATION PREDICTIONS
# ==========================================

print("\nEvaluating Context Model...")

predictions = []

with torch.no_grad():

    for start in range(0, len(x_val), BATCH_SIZE):

        batch = x_val[start:start + BATCH_SIZE].to(DEVICE)

        outputs = model(batch)

        predicted = torch.argmax(outputs, dim=1)

        predictions.extend(predicted.cpu().numpy())


predictions = np.array(predictions)


# ==========================================
# 8. CALCULATE METRICS
# ==========================================

accuracy = accuracy_score(y_val, predictions)

precision = precision_score(
    y_val,
    predictions,
    average="macro",
    zero_division=0
)

recall = recall_score(
    y_val,
    predictions,
    average="macro",
    zero_division=0
)

f1 = f1_score(
    y_val,
    predictions,
    average="macro",
    zero_division=0
)

print("\n========== CONTEXT MODEL RESULTS ==========")

print(f"Accuracy        : {accuracy:.4f}")
print(f"Macro Precision : {precision:.4f}")
print(f"Macro Recall    : {recall:.4f}")
print(f"Macro F1 Score  : {f1:.4f}")


# ==========================================
# 9. CLASSIFICATION REPORT
# ==========================================

report = classification_report(
    y_val,
    predictions,
    labels=np.arange(len(classes)),
    target_names=classes,
    zero_division=0
)

print("\nClassification Report:\n")
print(report)

with open(
    OUTPUT_DIR / "context_classification_report.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write(report)


# ==========================================
# 10. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_val,
    predictions,
    labels=np.arange(len(classes))
)

print("\nConfusion Matrix:\n")
print(cm)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=classes
)

fig, ax = plt.subplots(figsize=(9, 7))

disp.plot(
    cmap="Blues",
    ax=ax,
    values_format="d",
    xticks_rotation=30
)

plt.title("Context SNN-GWO Confusion Matrix")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "context_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 11. SAVE METRICS
# ==========================================

metrics = {
    "accuracy": float(accuracy),
    "precision_macro": float(precision),
    "recall_macro": float(recall),
    "f1_macro": float(f1),
    "train_samples": len(x_train_text),
    "validation_samples": len(x_val_text),
    "classes": classes
}

with open(
    OUTPUT_DIR / "context_metrics.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(metrics, file, indent=4)


print("\n===================================")
print("CONTEXT EVALUATION COMPLETED!")
print("===================================")

print("Saved files:")
print("1. context_classification_report.txt")
print("2. context_confusion_matrix.png")
print("3. context_metrics.json")
