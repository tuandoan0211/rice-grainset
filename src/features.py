"""Đo hình dạng (mm), màu và bề mặt của một hạt từ ảnh màu và mask."""
import cv2
import numpy as np

from src.config import MM_PER_PX


def _width_profile(contour: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Bề rộng hạt dọc theo trục dài (50 điểm), sau khi xoay hạt nằm ngang."""
    (cx, cy), (w, h), angle = cv2.minAreaRect(contour)
    if w < h:
        angle += 90
        w, h = h, w
    size = (int(np.ceil(w)) + 2, int(np.ceil(h)) + 2)
    m = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    m[:, 2] += [size[0] / 2 - cx, size[1] / 2 - cy]
    mask = np.zeros(shape, np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, -1)
    cols = (cv2.warpAffine(mask, m, size) > 127).sum(axis=0)
    cols = cols[cols > 0].astype(float)
    if len(cols) < 5:
        return np.zeros(50)
    return np.interp(np.linspace(0, len(cols) - 1, 50), np.arange(len(cols)), cols)


def extract(bgr: np.ndarray, mask: np.ndarray, mm_per_px: float = MM_PER_PX) -> dict | None:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(c)
    side = cv2.minAreaRect(c)[1]
    length, width = max(side), min(side)
    if area < 50 or width < 3:
        return None
    hull = cv2.convexHull(c)

    profile = _width_profile(c, mask.shape)
    ends = np.array([profile[3], profile[-4]]) / max(profile.max(), 1)

    # Bỏ viền vài pixel để màu nền và bóng ở rìa không ảnh hưởng.
    k = max(3, int(width * 0.12)) | 1
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    inner = cv2.erode(padded, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))[1:-1, 1:-1] > 0
    if inner.sum() < 30:
        inner = mask > 0

    lab = cv2.cvtColor(bgr.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    l, a, b = (lab[..., i][inner] for i in range(3))
    smooth = cv2.GaussianBlur(lab[..., 0], (0, 0), 1.0)
    detail = np.abs(smooth - cv2.GaussianBlur(lab[..., 0], (0, 0), 4.0))[inner]
    med = float(np.median(l))
    # Chỉ xét phần tối hơn xung quanh: vệt trắng (bạc bụng, phản quang) không phải hư hỏng.
    a_med, b_med = float(np.median(a)), float(np.median(b))

    return {
        "area_mm2": area * mm_per_px**2,
        "length_mm": length * mm_per_px,
        "width_mm": width * mm_per_px,
        "aspect": length / width,
        "solidity": area / max(cv2.contourArea(hull), 1),
        "end_blunt": float(ends.max()),       # gần 1: một đầu bị cắt phẳng
        "end_diff": float(abs(ends[0] - ends[1])),
        "L_mean": float(l.mean()),
        "a_mean": float(a.mean()),
        "ab_std": float(np.hypot(a.std(), b.std())),
        "L_low": float((med - np.percentile(l, 5)) / max(med, 5)),  # độ sẫm của 5% tối nhất
        "b_med": b_med,
        "stain_ratio": float(((np.hypot(a - a_med, b - b_med) > 6) & (l < med)).mean()),
        "texture": float(detail.mean()),
        "texture_rel": float(detail.mean() / max(l.mean(), 5) * 50),  # đã bù độ sáng
    }
