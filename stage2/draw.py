import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
precisions = ["16-bit", "8-bit", "4-bit"]
vram = [5.36, 3.02, 1.92]
accuracy = [0.90, 0.89, 0.88]
time_perQ = [0.0243, 0.0262, 0.0284]
def ToRatio(arr):
    arr = np.array(arr, dtype=float)
    if arr.max() > 1.0:
        arr = arr / 100.0
    return arr

accuracy = ToRatio(accuracy)

df = pd.DataFrame({
    "Precision": precisions,
    "VRAM (GB)": vram,
    "Accuracy": accuracy,
    "Time (s/Q)": time_perQ
})
df["Accuracy (%)"] = (df["Accuracy"] * 100).round(2)

print("\n[Stage 2] Same-precision Quantization – Summary")
print(df)

def AnnotateBars(ax, xs, ys, fmt, y_offset=0.01):
    for x, y in zip(xs, ys):
        ax.text(x, y + y_offset, fmt(y), ha="center", va="bottom", fontsize=9)
def SaveFig(name):
    plt.tight_layout()
    plt.savefig(f"{name}.png", dpi=300, bbox_inches="tight")

plt.figure(figsize=(7.2, 4.8))
xs = np.arange(len(df))
plt.bar(xs, df["VRAM (GB)"])
plt.xticks(xs, df["Precision"])
plt.ylabel("VRAM (GB)")
plt.title("Stage 2 – VRAM Usage(lower is better)")
AnnotateBars(plt.gca(), xs, df["VRAM (GB)"].values, lambda y: f"{y:.2f} GB", y_offset=0.05)
SaveFig("stage2_vram")
plt.show()

plt.figure(figsize=(7.2, 4.8))
plt.bar(xs, df["Accuracy"])
plt.xticks(xs, df["Precision"])
plt.ylabel("Accuracy")
plt.title("Stage 2 – Accuracy by Precision (higher is better)")
AnnotateBars(plt.gca(), xs, df["Accuracy"].values, lambda y: f"{y:.2%}", y_offset=0.01)
SaveFig("stage2_accuracy")
plt.show()

plt.figure(figsize=(7.2, 4.8))
plt.bar(xs, df["Time (s/Q)"])
plt.xticks(xs, df["Precision"])
plt.ylabel("Time (s/question)")
plt.title("Stage 2 – Generation Time by Precision (lower is better)")
AnnotateBars(plt.gca(), xs, df["Time (s/Q)"].values, lambda y: f"{y:.3f}s", y_offset=0.0002)
SaveFig("stage2_time")
plt.show()

