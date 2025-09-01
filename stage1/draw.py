import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
# 1. input data（输入数据）
selected_versions = ["V0","V5","V6","V10","V13","V15","V16","V17"]
accuracies = [0.29,0.36, 0.64, 0.83, 0.81, 0.81,0.89, 0.90]

# 2. output table（输出表格）
df = pd.DataFrame({
    "Version": selected_versions,
    "Accuracy": accuracies
})
df["Accuracy (%)"] = (df["Accuracy"] * 100).round(2)
print("Stage 1 – Selected Versions & Accuracies:")
print(df)

# 3. draw function（绘图函数）
def DrawGraph(ax, xs, ys, fmt="{:.2%}", y_offset=0.005):
    for x, y in zip(xs, ys):
        ax.text(x, y + y_offset, fmt.format(y),
                ha="center", va="bottom", fontsize=9)

# 4. bar graph（柱状图）
plt.figure(figsize=(8, 4.8))
xs = np.arange(len(df))
plt.bar(xs, df["Accuracy"])
plt.xticks(xs, df["Version"])
plt.ylabel("Accuracy")
plt.title("Stage 1 – Training Phase: Accuracy by Selected Version")
DrawGraph(plt.gca(), xs, df["Accuracy"].values)

# 5. line graph（折线图）
plt.figure(figsize=(8, 4.8))
plt.plot(xs, df["Accuracy"], marker="o")
plt.xticks(xs, df["Version"])
plt.ylabel("Accuracy")
plt.title("Stage 1 – Training Phase: Accuracy Trend (Selected Versions)")
DrawGraph(plt.gca(), xs, df["Accuracy"].values)

plt.tight_layout()
plt.savefig("stage1_accuracy_line.png", dpi=300)
plt.show()