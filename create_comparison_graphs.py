import json
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np

base = Path("evaluation")

with open(base / "context_metrics.json") as f:
    context = json.load(f)

with open(base / "emotion_results" / "emotion_metrics.json") as f:
    emotion = json.load(f)

with open(base / "posture_results" / "emotion_metrics.json") as f:
    posture = json.load(f)

models = ["Emotion", "Posture", "Context"]

metrics = {
    "Accuracy": [
        emotion["accuracy"] * 100,
        posture["accuracy"] * 100,
        context["accuracy"] * 100
    ],
    "Precision": [
        emotion["macro_precision"] * 100,
        posture["macro_precision"] * 100,
        context["precision_macro"] * 100
    ],
    "Recall": [
        emotion["macro_recall"] * 100,
        posture["macro_recall"] * 100,
        context["recall_macro"] * 100
    ],
    "F1 Score": [
        emotion["macro_f1_score"] * 100,
        posture["macro_f1_score"] * 100,
        context["f1_macro"] * 100
    ]
}

# Accuracy comparison
plt.figure(figsize=(8, 5))
bars = plt.bar(models, metrics["Accuracy"])
plt.title("Accuracy Comparison of Three SNN Models")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 105)
for bar, value in zip(bars, metrics["Accuracy"]):
    plt.text(bar.get_x() + bar.get_width()/2, value + 1,
             f"{value:.2f}%", ha="center")
plt.tight_layout()
plt.savefig(base / "accuracy_comparison.png", dpi=300)
plt.close()

# Precision, Recall and F1 comparison
x = np.arange(len(models))
width = 0.23

plt.figure(figsize=(9, 5))
for i, (name, values) in enumerate(metrics.items()):
    bars = plt.bar(x + (i - 1.5) * width, values, width, label=name)
    for bar, value in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width()/2, value + 1,
                 f"{value:.1f}", ha="center", fontsize=8)

plt.xticks(x, models)
plt.ylabel("Score (%)")
plt.title("Precision, Recall and F1 Comparison")
plt.ylim(0, 110)
plt.legend()
plt.tight_layout()
plt.savefig(base / "precision_recall_f1_comparison.png", dpi=300)
plt.close()

# Overall performance comparison
plt.figure(figsize=(10, 5))
for name, values in metrics.items():
    plt.plot(models, values, marker="o", linewidth=2, label=name)
plt.ylabel("Score (%)")
plt.ylim(0, 110)
plt.title("Overall Performance of Multimodal SNN-GWO Models")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(base / "overall_performance_comparison.png", dpi=300)
plt.close()

print("SUCCESS: 3 graphs created!")
print("Saved inside evaluation folder.")
