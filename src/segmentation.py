"""Tách hạt khỏi nền tối bằng Otsu, hình thái học và Watershed."""
import cv2
import numpy as np
from scipy.ndimage import maximum
from skimage.segmentation import watershed


def _ellipse(k: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def fill_holes(mask: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 255, -1)
    return filled


MAX_LEVEL = 35  # Trần của ngưỡng, để hạt sẫm nằm cạnh hạt sáng không bị mất.


def binarize(bgr: np.ndarray) -> np.ndarray:
    """Mask 0/255. Dùng kênh sáng nhất (V) vì hạt sẫm màu vẫn sáng hơn nền đen."""
    v = cv2.GaussianBlur(bgr.max(axis=2), (5, 5), 0)
    level, _ = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Otsu đặt mốc giữa hạt và nền; hạ xuống để không cắt mất rìa hạt vốn tối dần.
    mask = (v > min(0.6 * level, MAX_LEVEL)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _ellipse(5))
    return fill_holes(mask)


def split_touching(mask: np.ndarray, core_ratio: float = 0.55) -> np.ndarray:
    """Đánh số từng hạt; hạt dính nhau được tách bằng Watershed trên khoảng cách tới biên."""
    out = np.zeros(mask.shape, np.int32)
    x, y, w, h = cv2.boundingRect(mask)
    if w == 0:
        return out
    # Chừa 1 pixel nền quanh vùng có hạt; hạt chạm mép ảnh vẫn được tính đúng.
    x0, y0 = max(0, x - 1), max(0, y - 1)
    mask = mask[y0 : y + h + 1, x0 : x + w + 1]
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    n, comps = cv2.connectedComponents(mask)
    # Lõi tính riêng theo từng vùng, để vùng nhỏ cạnh vùng lớn không bị mất lõi.
    inside = mask > 0
    peak = np.append(0, maximum(dist[inside], comps[inside], np.arange(1, n)))
    core = ((dist > core_ratio * peak[comps]) & inside).astype(np.uint8)
    _, markers = cv2.connectedComponents(core)
    out[y0 : y + h + 1, x0 : x + w + 1] = watershed(-dist, markers, mask=inside)
    return out


def segment_center(view: np.ndarray) -> np.ndarray:
    """Mask của hạt nằm giữa ảnh; các hạt bên cạnh lọt vào khung bị bỏ."""
    labels = split_touching(binarize(view))
    h, w = labels.shape
    yy, xx = np.mgrid[:h, :w]
    near = np.exp(-(((xx - w / 2) / (w / 4)) ** 2 + ((yy - h / 2) / (h / 4)) ** 2))
    score = np.bincount(labels.ravel(), weights=near.ravel())
    score[0] = 0
    if score.max() <= 0:
        return np.zeros((h, w), np.uint8)
    return fill_holes((labels == int(score.argmax())).astype(np.uint8) * 255)
