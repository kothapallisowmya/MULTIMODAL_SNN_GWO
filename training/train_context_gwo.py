
import os
import json
import random
import copy
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from training.context_snn import ContextSNNClassifier


# ==================================================
# 1. CONFIGURATION
# ==================================================

SEED = 42

DATA_PATH = "datasets/context/context_clean.csv"
OUTPUT_DIR = "outputs/context_curve_training"

MAX_FEATURES = 5000
BATCH_SIZE = 64
EPOCHS = 20
SEARCH_EPOCHS = 2

GWO_WOLVES = 5
GWO_ITERATIONS = 3
DEVICE = torch.device("cpu")

os.makedirs(OUTPUT_DIR, exist_ok=True)


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


set_seed(SEED)

print("Device:", DEVICE)


# ==================================================
# 2. LOAD DATASET
# ==================================================

df = pd.read_csv(DATA_PATH)

df = df.dropna(subset=["posts", "predicted"]).copy()

df["posts"] = df["posts"].astype(str).str.strip()

df = df[df["posts"] != ""]

texts = df["posts"].tolist()
labels = df["predicted"].tolist()

encoder = LabelEncoder()
encoded_labels = encoder.fit_transform(labels)

classes = encoder.classes_.tolist()
NUM_CLASSES = len(classes)

print("\nDataset size:", len(df))
print("Classes:", classes)
print("\nClass distribution:")
print(df["predicted"].value_counts())


# ==================================================
# 3. STRATIFIED TRAIN / VALIDATION SPLIT
# ==================================================

x_train_text, x_val_text, y_train, y_val = train_test_split(
    texts,
    encoded_labels,
    test_size=0.20,
    random_state=SEED,
    stratify=encoded_labels
)


# ==================================================
# 4. TF-IDF FEATURE EXTRACTION
# ==================================================

vectorizer = TfidfVectorizer(
    max_features=MAX_FEATURES,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    sublinear_tf=True
)

x_train = vectorizer.fit_transform(x_train_text).toarray()
x_val = vectorizer.transform(x_val_text).toarray()

x_train = torch.tensor(x_train, dtype=torch.float32)
x_val = torch.tensor(x_val, dtype=torch.float32)

y_train = torch.tensor(y_train, dtype=torch.long)
y_val = torch.tensor(y_val, dtype=torch.long)

print("\nTraining shape:", x_train.shape)
print("Validation shape:", x_val.shape)


# ==================================================
# 5. DATA LOADERS
# ==================================================

train_dataset = TensorDataset(x_train, y_train)
val_dataset = TensorDataset(x_val, y_val)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ==================================================
# 6. CLASS WEIGHTS
# ==================================================

class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(NUM_CLASSES),
    y=y_train.numpy()
)

class_weights = torch.tensor(
    class_weights,
    dtype=torch.float32
)

print("\nClass weights:", class_weights)


# ==================================================
# 7. TRAIN ONE MODEL
# ==================================================

def train_model(params, epochs, return_history=False):

    model = ContextSNNClassifier(
        input_dim=x_train.shape[1],
        num_classes=NUM_CLASSES,
        hidden_size=params["hidden_size"],
        beta=params["beta"],
        threshold=params["threshold"],
        dropout=params["dropout"],
        time_steps=5
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(DEVICE)
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=params["lr"],
        weight_decay=params["weight_decay"]
    )

    best_f1 = 0.0
    best_state = None
    history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": []
    }
    for epoch in range(epochs):

        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for bx, by in train_loader:

            bx = bx.to(DEVICE)
            by = by.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(bx)

            loss = criterion(outputs, by)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0
            )

            optimizer.step()
            running_loss += loss.item() * bx.size(0)

            predicted = outputs.argmax(dim=1)
            correct += (predicted == by).sum().item()
            total += by.size(0)

        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        predictions = []
        actual = []

        with torch.no_grad():

            for bx, by in val_loader:

                
                bx = bx.to(DEVICE)
                by = by.to(DEVICE)

                outputs = model(bx)
                loss = criterion(outputs, by)

                val_loss += loss.item() * bx.size(0)

                predicted = outputs.argmax(dim=1)
                val_correct += (predicted == by).sum().item()
                val_total += by.size(0)
                predicted = outputs.argmax(dim=1)

                predictions.extend(predicted.cpu().numpy())
                actual.extend(by.numpy())

        score = f1_score(
            actual,
            predictions,
            average="macro",
            zero_division=0
        )

        if score > best_f1:

            best_f1 = score

            best_state = copy.deepcopy(
                model.state_dict()
            )
        train_epoch_loss = running_loss / total
        train_epoch_accuracy = correct / total

        val_epoch_loss = val_loss / val_total
        val_epoch_accuracy = val_correct / val_total

        history["train_loss"].append(train_epoch_loss)
        history["train_accuracy"].append(train_epoch_accuracy)
        history["val_loss"].append(val_epoch_loss)
        history["val_accuracy"].append(val_epoch_accuracy)

        print(
            f"Epoch {epoch+1}/{epochs} | "
            f"Train Loss: {train_epoch_loss:.4f} | "
            f"Train Acc: {train_epoch_accuracy:.4f} | "
            f"Val Loss: {val_epoch_loss:.4f} | "
            f"Val Acc: {val_epoch_accuracy:.4f}"
        )
    if return_history:
        return best_f1, best_state, history

    return best_f1, best_state
# ==================================================
# 8. GREY WOLF OPTIMIZATION
# ==================================================

LOWER = np.array([
    0.0001,
    0.80,
    0.50,
    64,
    0.10,
    0.000001
])

UPPER = np.array([
    0.005,
    0.99,
    1.50,
    192,
    0.50,
    0.001
])


def decode(position):

    return {
        "lr": float(position[0]),
        "beta": float(position[1]),
        "threshold": float(position[2]),
        "hidden_size": int(
            min([64, 128, 192],
                key=lambda x: abs(x - position[3]))
        ),
        "dropout": float(position[4]),
        "weight_decay": float(position[5])
    }


def fitness(position):

    params = decode(position)

    score, _ = train_model(
        params,
        SEARCH_EPOCHS
    )

    print(
        "GWO candidate:",
        params,
        "| Macro F1:",
        round(score, 4)
    )

    return 1.0 - score


def gwo_optimize():

    wolves = np.random.uniform(
        LOWER,
        UPPER,
        (GWO_WOLVES, len(LOWER))
    )

    alpha = None
    beta_wolf = None
    delta = None

    alpha_score = float("inf")
    beta_score = float("inf")
    delta_score = float("inf")

    for iteration in range(GWO_ITERATIONS):

        print(
            f"\nGWO Iteration {iteration + 1}/"
            f"{GWO_ITERATIONS}"
        )

        for i in range(GWO_WOLVES):

            score = fitness(wolves[i])

            if score < alpha_score:

                delta_score = beta_score
                delta = beta_wolf

                beta_score = alpha_score
                beta_wolf = alpha

                alpha_score = score
                alpha = wolves[i].copy()

            elif score < beta_score:

                delta_score = beta_score
                delta = beta_wolf

                beta_score = score
                beta_wolf = wolves[i].copy()

            elif score < delta_score:

                delta_score = score
                delta = wolves[i].copy()

        if delta is None:
            delta = alpha.copy()

        if beta_wolf is None:
            beta_wolf = alpha.copy()

        a = 2 - 2 * (
            iteration / max(GWO_ITERATIONS - 1, 1)
        )
        

        for i in range(GWO_WOLVES):
            candidates = []

            for leader in [alpha, beta_wolf, delta]:

                r1 = np.random.random(len(LOWER))
                r2 = np.random.random(len(LOWER))

                A = 2 * a * r1 - a
                C = 2 * r2

                D = np.abs(C * leader - wolves[i])

                candidate = leader - A * D
                candidates.append(candidate)

            x1, x2, x3 = candidates
                    
            wolves[i] = np.clip(
                (x1 + x2 + x3) / 3,
                LOWER,
                UPPER
            )

        print("Best GWO fitness:", alpha_score)

    return decode(alpha)


# ==================================================
# 9. RUN GWO
# ==================================================

print("\nStarting Grey Wolf Optimization...")

best_params = gwo_optimize()

print("\nBest GWO parameters:")
print(best_params)


# ==================================================
# 10. FINAL TRAINING
# ==================================================

print("\nStarting final Context SNN training...")

final_f1, best_state, history = train_model(
    best_params,
    EPOCHS,
    return_history=True
)
history_df = pd.DataFrame(history)
history_df.insert(0, "epoch", range(1, len(history_df) + 1))

history_df.to_csv(
    os.path.join(OUTPUT_DIR, "context_training_history.csv"),
    index=False
)

print("Training history saved successfully!")

if best_state is None:
    raise RuntimeError("Model training failed.")

model = ContextSNNClassifier(
    input_dim=x_train.shape[1],
    num_classes=NUM_CLASSES,
    hidden_size=best_params["hidden_size"],
    beta=best_params["beta"],
    threshold=best_params["threshold"],
    dropout=best_params["dropout"],
    time_steps=5
).to(DEVICE)

model.load_state_dict(best_state)
model.eval()


# ==================================================
# 11. FINAL EVALUATION
# ==================================================

predictions = []
actual = []

with torch.no_grad():

    for bx, by in val_loader:

        outputs = model(bx.to(DEVICE))

        predicted = outputs.argmax(dim=1)

        predictions.extend(predicted.cpu().numpy())
        actual.extend(by.numpy())


accuracy = accuracy_score(actual, predictions)

precision = precision_score(
    actual, predictions,
    average="macro",
    zero_division=0
)

recall = recall_score(
    actual, predictions,
    average="macro",
    zero_division=0
)

f1 = f1_score(
    actual, predictions,
    average="macro",
    zero_division=0
)

print("\n========== FINAL RESULTS ==========")

print("Accuracy :", accuracy)
print("Precision:", precision)
print("Recall   :", recall)
print("Macro F1 :", f1)

print("\nClassification Report:")

print(
    classification_report(
        actual,
        predictions,
        target_names=classes,
        zero_division=0
    )
)

print("\nConfusion Matrix:")

print(
    confusion_matrix(actual, predictions)
)


# ==================================================
# 12. SAVE MODEL AND ARTIFACTS
# ==================================================

torch.save(
    {
        "model_type": "ContextSNNClassifier",
        "state_dict": model.state_dict(),
        "classes": classes,
        "params": best_params,
        "image_size": None,
        "time_steps": 5,
        "input_dim": MAX_FEATURES
    },
    os.path.join(OUTPUT_DIR, "context_snn_gwo.pth")
)

joblib.dump(
    vectorizer,
    os.path.join(OUTPUT_DIR, "tfidf_vectorizer.joblib")
)

joblib.dump(
    encoder,
    os.path.join(OUTPUT_DIR, "label_encoder.joblib")
)

metrics = {
    "accuracy": float(accuracy),
    "precision_macro": float(precision),
    "recall_macro": float(recall),
    "f1_macro": float(f1),
    "best_params": best_params,
    "classes": classes,
    "train_samples": len(y_train),
    "validation_samples": len(y_val)
}

with open(
    os.path.join(OUTPUT_DIR, "metrics.json"),
    "w"
) as f:

    json.dump(metrics, f, indent=4)


print("\n===================================")
print("CONTEXT SNN + GWO TRAINING COMPLETE")
print("===================================")
print("Saved model:", OUTPUT_DIR)
print("Best Macro F1:", f1)
