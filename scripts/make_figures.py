"""Vẽ bảng nhầm lẫn và ảnh minh họa cho báo cáo."""
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import LABELS, RESULTS, ROOT, UNKNOWN
from src.pipeline import analyze_image

RGB = {"Tốt": (60, 200, 60), "Vỡ": (235, 60, 60), "Hỏng": (255, 165, 0), "Tạp chất": (200, 90, 235), UNKNOWN: (200, 200, 200)}

fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
for ax, name, title in zip(axes, ("predictions_test", "predictions_batch"), ("Tập test từng hạt (hai góc)", "Ảnh nhiều hạt, phần chấm (một góc)")):
    df = pd.read_csv(RESULTS / f"{name}.csv", encoding="utf-8-sig")
    if "part" in df:
        df = df[df.part == "chấm"]
    n = pd.crosstab(df.label, df.pred).reindex(index=LABELS, columns=[*LABELS, UNKNOWN], fill_value=0)
    pct = n.div(n.sum(axis=1), axis=0)
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    for i in range(n.shape[0]):
        for j in range(n.shape[1]):
            ax.text(j, i, f"{n.iat[i, j]}\n{pct.iat[i, j]:.0%}", ha="center", va="center", fontsize=9, color="white" if pct.iat[i, j] > 0.55 else "black")
    ax.set_xticks(range(n.shape[1]), n.columns, rotation=20)
    ax.set_yticks(range(n.shape[0]), n.index)
    ax.set(title=title, xlabel="Máy xếp loại", ylabel="Nhãn chuyên gia")
plt.tight_layout()
plt.savefig(RESULTS / "confusion.png", dpi=110)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
for ax, path in zip(axes.flat, [sorted((ROOT / "samples").glob("*.jpg"))[i] for i in (0, 1, 2, 7)]):
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    out = analyze_image(img)
    vis = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    for g in out["grains"]:
        cv2.drawContours(vis, [g["contour"]], -1, RGB[g["label"]], 6)
    ax.imshow(vis[900:2500, 1700:4100])
    ax.set_title(path.stem)
    ax.axis("off")
fig.suptitle("Xanh lá: Tốt · Đỏ: Vỡ · Cam: Hỏng · Tím: Tạp chất")
plt.tight_layout()
plt.savefig(RESULTS / "examples.png", dpi=80)
