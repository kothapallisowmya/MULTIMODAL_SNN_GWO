import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("evaluation/fusion_manual_test_results.csv")

columns = ["Scenario", "Emotion", "Posture", "Context", "Overall_State"]
table_data = df[columns].values.tolist()

fig, ax = plt.subplots(figsize=(14, 5))
ax.axis("off")

ax.set_title(
    "Multimodal SNN-GWO Fusion Testing Results",
    fontsize=17,
    pad=18
)

table = ax.table(
    cellText=table_data,
    colLabels=["Scenario", "Emotion", "Posture", "Context", "Overall State"],
    cellLoc="center",
    bbox=[0, 0.08, 1, 0.72]
)

table.auto_set_font_size(False)
table.set_fontsize(11)

plt.savefig(
    "evaluation/fusion_outcome_summary.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
print("Updated fusion summary saved!")
