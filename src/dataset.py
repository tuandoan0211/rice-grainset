"""Đọc GrainSet trực tiếp từ file zip, không cần giải nén."""
import re
import zipfile

import cv2
import numpy as np

from src.config import CODE_TO_LABEL, RICE_ZIP

_NAME = re.compile(r"rice/(train|test)/\d+_([^/]+)/([^/]+)\.png$")


def list_kernels(split: str) -> list[dict]:
    with zipfile.ZipFile(RICE_ZIP) as z:
        rows = []
        for name in z.namelist():
            m = _NAME.match(name)
            if m and m.group(1) == split:
                rows.append({"path": name, "code": m.group(2), "label": CODE_TO_LABEL[m.group(2)], "id": m.group(3)})
    return rows


def decode(data: bytes, gray: bool = False) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)


def split_views(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mỗi ảnh ghép hai góc chụp (trên, dưới) của cùng một hạt."""
    half = img.shape[1] // 2
    return img[:, :half], img[:, half:]


def mask_path(image_path: str) -> str:
    return "rice/mask/" + image_path.rsplit("/", 1)[1]
