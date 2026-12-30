"""
Trích đặc trưng từng hạt ra results/features_<split>.csv.
  python scripts/extract_features.py train --per-code 1000
  python scripts/extract_features.py test
Hạt được tách bằng thuật toán của đồ án; mask chuẩn chỉ dùng để tính IoU/Dice.
"""
import argparse
import random
import sys
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import RESULTS, RICE_ZIP
from src.dataset import decode, list_kernels, mask_path, split_views
from src.features import extract
from src.segmentation import segment_center

_zip = None


def _init():
    global _zip
    cv2.setNumThreads(1)
    _zip = zipfile.ZipFile(RICE_ZIP)


def process(row: dict) -> list[dict]:
    img = decode(_zip.read(row["path"]))
    truth = decode(_zip.read(mask_path(row["path"])), gray=True)
    out = []
    for side, view, ref in zip(("UP", "DOWN"), split_views(img), split_views(truth)):
        mask = segment_center(view)
        a, b = mask > 0, ref > 127
        inter = np.count_nonzero(a & b)
        base = {"id": row["id"], "view": side, "code": row["code"], "label": row["label"],
                "iou": inter / max(np.count_nonzero(a | b), 1), "dice": 2 * inter / max(a.sum() + b.sum(), 1)}
        out.append({**base, **(extract(view, mask) or {})})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=("train", "test"))
    ap.add_argument("--per-code", type=int, default=0, help="Số hạt tối đa mỗi mã nhãn (0 = tất cả)")
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()

    groups = defaultdict(list)
    for r in list_kernels(args.split):
        groups[r["code"]].append(r)
    rows = []
    for code, items in sorted(groups.items()):
        random.Random(0).shuffle(items)
        rows += items[: args.per_code or None]

    with ProcessPoolExecutor(args.workers, initializer=_init) as ex:
        df = pd.DataFrame([r for part in ex.map(process, rows, chunksize=32) for r in part])
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / f"features_{args.split}.csv", index=False, encoding="utf-8-sig", float_format="%.5g")
    print(f"{len(rows)} hạt, {len(df)} góc chụp")
    print(df.groupby("code")[["iou", "dice"]].agg(["mean", "median"]).round(3).to_string())


if __name__ == "__main__":
    main()
