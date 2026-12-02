
import os
import pandas as pd
import matplotlib.pyplot as plt

HISTORY_PATH = "outputs/posture_curve_training/posture_training_history.csv"
OUTPUT_DIR = "evaluation"

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(HISTORY_PATH)

# Accuracy Curve
plt.figure(figsize=(8, 5))
plt.plot(df["epoch"], df["train_accuracy"], label="Training Accuracy")
plt.plot(df["epoch"], df["val_accuracy"], label="Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Posture SNN - Accuracy Curve")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "posture_accuracy_curve.png"))
plt.close()

# Loss Curve
plt.figure(figsize=(8, 5))
plt.plot(df["epoch"], df["train_loss"], label="Training Loss")
plt.plot(df["epoch"], df["val_loss"], label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Posture SNN - Loss Curve")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "posture_loss_curve.png"))
plt.close()

print("SUCCESS: Posture accuracy and loss curves created!")
