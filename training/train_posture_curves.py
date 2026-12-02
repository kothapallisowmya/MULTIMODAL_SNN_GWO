
import os
import copy
import json
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from PIL import Image
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from sklearn.metrics import f1_score, accuracy_score

from posture_snn import SNNPostureClassifier


# ==========================================
# 1. CONFIGURATION
# ==========================================

DATA_DIR = "datasets/posture"
CHECKPOINT_PATH = "pretrained_models/posture/posture_snn_gwo.pth"
OUTPUT_DIR = "outputs/posture_curve_training"

IMAGE_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 20
SEED = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

os.makedirs(OUTPUT_DIR, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ==========================================
# 2. LOAD CHECKPOINT PARAMETERS
# ==========================================

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False
)

classes = checkpoint["classes"]
params = checkpoint["params"]

print("Classes:", classes)
print("Device:", DEVICE)


# ==========================================
# 3. DATASET
# ==========================================

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5)
    )
])


class PostureDataset(Dataset):

    def __init__(self, root_dir):
        self.samples = []

        for label_index, class_name in enumerate(classes):
            class_dir = os.path.join(root_dir, class_name)

            if not os.path.isdir(class_dir):
                raise FileNotFoundError(class_dir)

            for filename in os.listdir(class_dir):
                if filename.lower().endswith(
                    (".jpg", ".jpeg", ".png", ".bmp")
                ):
                    self.samples.append((
                        os.path.join(class_dir, filename),
                        label_index
                    ))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]

        image = Image.open(path).convert("RGB")
        image = transform(image)

        return image, label


dataset = PostureDataset(DATA_DIR)

train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size

generator = torch.Generator().manual_seed(SEED)

train_dataset, val_dataset = random_split(
    dataset,
    [train_size, val_size],
    generator=generator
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


# ==========================================
# 4. MODEL
# ==========================================

model = SNNPostureClassifier(
    num_classes=len(classes),
    hidden_size=params["hidden_size"],
    beta=params["beta"],
    threshold=params["threshold"],
    dropout=params["dropout"],
    time_steps=checkpoint["time_steps"]
).to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=params["lr"],
    weight_decay=params["weight_decay"]
)


# ==========================================
# 5. TRAINING
# ==========================================

history = []
best_f1 = 0.0
best_state = None

for epoch in range(EPOCHS):

    model.train()

    train_loss = 0.0
    train_predictions = []
    train_actual = []

    for images, labels in train_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        train_loss += loss.item()

        predictions = outputs.argmax(dim=1)

        train_predictions.extend(predictions.cpu().numpy())
        train_actual.extend(labels.cpu().numpy())

    train_loss /= len(train_loader)

    train_accuracy = accuracy_score(
        train_actual,
        train_predictions
    )


    # ======================================
    # VALIDATION
    # ======================================

    model.eval()

    val_loss = 0.0
    val_predictions = []
    val_actual = []

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            val_loss += loss.item()

            predictions = outputs.argmax(dim=1)

            val_predictions.extend(predictions.cpu().numpy())
            val_actual.extend(labels.cpu().numpy())

    val_loss /= len(val_loader)

    val_accuracy = accuracy_score(
        val_actual,
        val_predictions
    )

    val_f1 = f1_score(
        val_actual,
        val_predictions,
        average="macro",
        zero_division=0
    )

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "val_loss": val_loss,
        "val_accuracy": val_accuracy,
        "val_macro_f1": val_f1
    })

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] "
        f"Train Acc: {train_accuracy:.4f} "
        f"Val Acc: {val_accuracy:.4f} "
        f"Val F1: {val_f1:.4f}"
    )

    if val_f1 > best_f1:

        best_f1 = val_f1

        best_state = copy.deepcopy(
            model.state_dict()
        )


# ==========================================
# 6. SAVE HISTORY
# ==========================================

history_df = pd.DataFrame(history)

history_path = os.path.join(
    OUTPUT_DIR,
    "posture_training_history.csv"
)

history_df.to_csv(history_path, index=False)


# ==========================================
# 7. SAVE BEST MODEL
# ==========================================

torch.save({
    "model_type": checkpoint["model_type"],
    "state_dict": best_state,
    "classes": classes,
    "params": params,
    "image_size": IMAGE_SIZE,
    "time_steps": checkpoint["time_steps"]
}, os.path.join(
    OUTPUT_DIR,
    "posture_snn_gwo_curves.pth"
))


# ==========================================
# 8. SAVE METRICS
# ==========================================

metrics = {
    "best_validation_macro_f1": float(best_f1),
    "best_validation_accuracy": float(
        history_df.loc[
            history_df["val_macro_f1"].idxmax(),
            "val_accuracy"
        ]
    )
}

with open(
    os.path.join(OUTPUT_DIR, "metrics.json"),
    "w"
) as file:
    json.dump(metrics, file, indent=4)


print("\nPOSTURE TRAINING COMPLETE!")
print("Best validation Macro F1:", best_f1)
print("Saved history:", history_path)
