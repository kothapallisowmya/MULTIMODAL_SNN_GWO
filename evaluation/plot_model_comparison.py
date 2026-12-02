import matplotlib.pyplot as plt
import numpy as np

models = ["Emotion SNN-GWO", "Posture SNN-GWO", "Context SNN-GWO"]

accuracy  = [95.82, 95.83, 74.03]
precision = [93.38, 95.97, 66.87]
recall    = [95.53, 95.83, 70.37]
f1_score  = [94.23, 95.85, 68.35]

x = np.arange(len(models))
width = 0.18

fig, ax = plt.subplots(figsize=(12, 7))

bars1 = ax.bar(x - 1.5*width, accuracy, width, label="Accuracy")
bars2 = ax.bar(x - 0.5*width, precision, width, label="Precision")
bars3 = ax.bar(x + 0.5*width, recall, width, label="Recall")
bars4 = ax.bar(x + 1.5*width, f1_score, width, label="F1-score")

ax.set_title("Individual Model Performance Comparison", fontsize=16)
ax.set_ylabel("Performance (%)")
ax.set_xlabel("Models")
ax.set_xticks(x)
ax.set_xticklabels(models)
ax.set_ylim(0, 110)
ax.legend()
ax.grid(axis="y", linestyle="--", alpha=0.4)

for bars in [bars1, bars2, bars3, bars4]:
    ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)

plt.tight_layout()

plt.savefig(
    "evaluation/model_performance_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Comparison graph saved successfully!")
