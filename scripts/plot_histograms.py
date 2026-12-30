"""Vẽ phân bố đặc trưng của từng nhãn trên tập train để chọn ngưỡng bằng mắt."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import LABELS, RESULTS

COLORS = {"Tốt": "#2a9d5c", "Vỡ": "#d1495b", "Hỏng": "#e09f3e", "Tạp chất": "#5b6bbf"}


def main():
    df = pd.read_csv(RESULTS / "features_train.csv", encoding="utf-8-sig")
    cols = [c for c in df.columns if c not in ("id", "view", "code", "label", "iou", "dice")]
    rows = int(np.ceil(len(cols) / 4))
    fig, axes = plt.subplots(rows, 4, figsize=(18, 3.2 * rows))
    for ax, col in zip(axes.flat, cols):
        lo, hi = df[col].quantile([0.005, 0.995])
        for label in LABELS:
            ax.hist(df.loc[df.label == label, col].clip(lo, hi), bins=np.linspace(lo, hi, 50), density=True,
                    histtype="step", linewidth=1.8, color=COLORS[label], label=label)
        ax.set_title(col)
        ax.set_yticks([])
    for ax in axes.flat[len(cols):]:
        ax.axis("off")
    axes.flat[0].legend()
    plt.tight_layout()
    plt.savefig(RESULTS / "histograms_train.png", dpi=80)


if __name__ == "__main__":
    main()
