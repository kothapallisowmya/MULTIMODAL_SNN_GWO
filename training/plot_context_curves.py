
import os
import pandas as pd
import matplotlib.pyplot as plt

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs", "context_curve_training")
EVALUATION_DIR = os.path.join(BASE_DIR, "evaluation")

os.makedirs(EVALUATION_DIR, exist_ok=True)

# Load training history
csv_path = os.path.join(OUTPUT_DIR, "context_training_history.csv")
df = pd.read_csv(csv_path)

# Accuracy Curve
plt.figure(figsize=(9, 5))
plt.plot(df["epoch"], df["train_accuracy"] * 100, marker="o", label="Training Accuracy")
plt.plot(df["epoch"], df["val_accuracy"] * 100, marker="o", label="Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("Context SNN-GWO Accuracy Curve")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(EVALUATION_DIR, "context_accuracy_curve.png"), dpi=300)
plt.close()

# Loss Curve
plt.figure(figsize=(9, 5))
plt.plot(df["epoch"], df["train_loss"], marker="o", label="Training Loss")
plt.plot(df["epoch"], df["val_loss"], marker="o", label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Context SNN-GWO Loss Curve")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(EVALUATION_DIR, "context_loss_curve.png"), dpi=300)
plt.close()

print("SUCCESS: Context accuracy and loss curves created!")
print("Saved inside evaluation folder.")
