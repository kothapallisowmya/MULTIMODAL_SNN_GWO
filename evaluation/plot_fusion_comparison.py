import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

df = pd.read_csv("evaluation/fusion_manual_test_results.csv")

scenarios = df["Scenario"]
x = np.arange(len(scenarios))
width = 0.25

fig, ax = plt.subplots(figsize=(12, 7))

b1 = ax.bar(x - width, df["Emotion_Confidence"], width, label="Emotion")
b2 = ax.bar(x, df["Posture_Confidence"], width, label="Posture")
b3 = ax.bar(x + width, df["Context_Confidence"], width, label="Context")

ax.set_title("Multimodal Fusion - Manual Test Confidence Comparison")
ax.set_ylabel("Model Confidence (%)")
ax.set_xlabel("Test Scenarios")
ax.set_xticks(x)
ax.set_xticklabels(scenarios)
ax.set_ylim(0, 115)
ax.legend()
ax.grid(axis="y", linestyle="--", alpha=0.4)

for bars in [b1, b2, b3]:
    ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)

plt.tight_layout()
plt.savefig(
    "evaluation/fusion_confidence_comparison.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()

print("Fusion visualization saved successfully!")
