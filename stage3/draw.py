import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
combos = ["16-8-8-16", "16-8-4-16", "16-4-8-16", "16-4-4-16"]
vram = [3.14, 2.4, 2.8, 2.04]
accuracy = [0.89, 0.88, 0.88, 0.88]
time_perQ = [0.2079, 0.2099, 0.1339, 0.1210]

def ToRatio(arr):
    arr = np.array(arr, dtype=float)
    if arr.max() > 1.0:  # 视为百分数
        arr = arr / 100.0
    return arr

accuracy = ToRatio(accuracy)

df = pd.DataFrame({
    "Combo": combos,
    "VRAM (GB)": vram,
    "Accuracy": accuracy,
    "Time (s/Q)": time_perQ
})
df["Accuracy (%)"] = (df["Accuracy"] * 100).round(2)

print("\n[Stage 3] Layer-wise Mixed Precision – Summary")
print(df)

def AnnotateBars(ax, xs, ys, fmt, y_offset=0.01):
    for x, y in zip(xs, ys):
        ax.text(x, y + y_offset, fmt(y), ha="center", va="bottom", fontsize=9)

def SaveFig(name):
    plt.tight_layout()
    plt.savefig(f"{name}.png", dpi=300, bbox_inches="tight")


xs = np.arange(len(df))

# 显存（越低越好）
plt.figure(figsize=(8, 4.6))
plt.bar(xs, df["VRAM (GB)"])
plt.xticks(xs, df["Combo"], rotation=15)
plt.ylabel("VRAM (GB)")
plt.title("Stage 3 – VRAM by Layer-wise Combo (lower is better)")
AnnotateBars(plt.gca(), xs, df["VRAM (GB)"].values, lambda y: f"{y:.2f} GB", y_offset=0.005)
SaveFig("stage3_vram")
plt.show()

# 准确率（越高越好）
plt.figure(figsize=(8, 4.6))
plt.bar(xs, df["Accuracy"])
plt.xticks(xs, df["Combo"], rotation=15)
plt.ylabel("Accuracy")
plt.title("Stage 3 – Accuracy by Layer-wise Combo (higher is better)")
AnnotateBars(plt.gca(), xs, df["Accuracy"].values, lambda y: f"{y:.2%}", y_offset=0.0005)
SaveFig("stage3_accuracy")
plt.show()

# 生成时间（越低越好）
plt.figure(figsize=(8, 4.6))
plt.bar(xs, df["Time (s/Q)"])
plt.xticks(xs, df["Combo"], rotation=15)
plt.ylabel("Time (s/question)")
plt.title("Stage 3 – Generation Time by Layer-wise Combo (lower is better)")
AnnotateBars(plt.gca(), xs, df["Time (s/Q)"].values, lambda y: f"{y:.2f}s", y_offset=0.0005)
SaveFig("stage3_time")
plt.show()


plt.figure(figsize=(7.2, 5.2))
sizes = (df["VRAM (GB)"] / df["VRAM (GB)"].max() * 400)  # 显存越大点越大
plt.scatter(df["Time (s/Q)"], df["Accuracy"], s=sizes)
for c, x, y in zip(df["Combo"], df["Time (s/Q)"], df["Accuracy"]):
    plt.text(x, y + 0.006, c, ha="center", va="bottom", fontsize=9)
plt.xlabel("Time (s per question)  (lower is better)")
plt.ylabel("Accuracy  (higher is better)")
plt.title("Stage 3 – Accuracy vs Time (Bubble size ∝ VRAM)")
# 参考线
plt.axvline(df["Time (s/Q)"].min(), linestyle="--", linewidth=1)
plt.axhline(df["Accuracy"].max(), linestyle="--", linewidth=1)
SaveFig("stage3_tradeoff_scatter")
plt.show()

