import numpy as np
import matplotlib.pyplot as plt

# ======================================
# Data (fill with your values)
# ======================================
data = {
    "Small":  [7.44, 8.36, 8.36],
    "Medium": [42.87, 48.56, 43.18],
    "Hard":   [62.82, 61.73, 95.68],
}

# Label templates
labels_map = {
    "Small":  ["Generic", "Trained on Medium", "Trained on Hard"],
    "Medium": ["Generic", "Trained on Small",  "Trained on Hard"],
    "Hard":   ["Generic", "Trained on Medium", "Trained on Small"],
}

# ======================================
# Param: font size for "Small" complexity labels
# ======================================
SMALL_LABEL_FONTSIZE = 7   # << adjust here

# ======================================
# Plot
# ======================================
complexities = list(data.keys())
values = np.array(list(data.values()))

x = np.arange(len(complexities))
bar_w = 0.25

fig, ax = plt.subplots(figsize=(8, 5))
offsets = (-bar_w, 0.0, bar_w)

for j in range(3):  # 3 bars per group
    bars = ax.bar(x + offsets[j], values[:, j], width=bar_w)
    for i, rect in enumerate(bars):
        h = rect.get_height()
        raw_label = labels_map[complexities[i]][j]

        if complexities[i] == "Small":
            # --- Special: split into 2 lines if "Trained on ..." ---
            if raw_label.startswith("Trained on"):
                parts = raw_label.split()
                if len(parts) == 3:  # "Trained on X"
                    label = f"{parts[0]} {parts[1]}\n{parts[2]}"
                else:
                    label = raw_label
            else:
                label = raw_label

            ax.annotate(f"{label}\n{h:.2f}",
                        xy=(rect.get_x() + rect.get_width()/2, h/2),
                        ha="center", va="center",
                        rotation=0,
                        color="white", fontsize=SMALL_LABEL_FONTSIZE, weight="bold")

        else:
            # --- Medium and Hard: vertical inside bar ---
            ax.annotate(f"{raw_label}\n{h:.2f}",
                        xy=(rect.get_x() + rect.get_width()/2, h/2),
                        ha="center", va="center",
                        rotation=90,
                        color="white", fontsize=8, weight="bold")

ax.set_xticks(x)
ax.set_xticklabels(complexities)
ax.set_xlabel("Test Complexity")
ax.set_ylabel("Average Tardiness Cost")
ax.set_title("Cross-evaluation Histogram")

plt.tight_layout()
plt.savefig("manual_triplet_hist_mixed.png", dpi=300)
plt.close()
print("✅ Saved histogram to manual_triplet_hist_mixed.png")
