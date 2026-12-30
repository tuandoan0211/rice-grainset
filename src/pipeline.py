"""Xử lý một ảnh nhiều hạt: tách, đo, phân loại. Dùng chung cho app và đánh giá."""
import cv2
import numpy as np
from scipy.ndimage import find_objects

from src.config import MM_PER_PX, UNKNOWN
from src.features import extract
from src.rules import classify
from src.segmentation import binarize, split_touching

MIN_AREA_MM2 = 1.5  # Nhỏ hơn mức này coi là bụi.


def analyze_image(bgr: np.ndarray, mm_per_px: float = MM_PER_PX) -> dict:
    """Trả về mask, bản đồ nhãn và danh sách hạt (đánh số từ trên xuống)."""
    mask = binarize(bgr)
    labels = split_touching(mask)
    h_img, w_img = mask.shape
    found = []
    areas = np.bincount(labels.ravel())
    for lab, box in enumerate(find_objects(labels), 1):
        if box is None:
            continue
        y, x = box[0].start, box[1].start
        h, w = box[0].stop - y, box[1].stop - x
        if areas[lab] * mm_per_px**2 < MIN_AREA_MM2:
            continue
        pad = 6
        x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(w_img, x + w + pad), min(h_img, y + h + pad)
        single = (labels[y0:y1, x0:x1] == lab).astype(np.uint8) * 255
        found.append((y, x, w, h, single, (x0, y0, x1, y1)))

    grains = []
    for gid, (y, x, w, h, single, (x0, y0, x1, y1)) in enumerate(sorted(found, key=lambda g: g[:2]), 1):
        feats = extract(bgr[y0:y1, x0:x1], single, mm_per_px)
        if x <= 0 or y <= 0 or x + w >= w_img or y + h >= h_img:
            label, reason = UNKNOWN, "chạm mép ảnh"
        else:
            label, reason = classify([feats])
        contours, _ = cv2.findContours(single, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contour = max(contours, key=cv2.contourArea) + np.array([x0, y0])
        grains.append({"grain_id": gid, "label": label, "reason": reason, "x": int(x), "y": int(y),
                       "w": int(w), "h": int(h), **(feats or {}), "contour": contour})
    return {"mask": mask, "labels": labels, "grains": grains}
