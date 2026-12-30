"""
Phân loại bằng luật if-else, không dùng học máy.

Ngưỡng chọn từ biểu đồ (results/histograms_train.png), phân vị và so vài mức trên phần
"chọn" của dữ liệu (src/splits.py).
Cố ý KHÔNG dùng "hạt dài" hay "hạt sáng" làm dấu hiệu Hỏng: trong GrainSet hai đặc điểm
này đi theo lô chụp chứ không theo bệnh của hạt. Hạt dài chỉ bị loại khi đồng thời vàng.
"""
import numpy as np

from src.config import UNKNOWN

THRESHOLDS = {
    # Hạt Tốt: 99% dài từ 4,9 mm trở lên.
    "short_length_mm": 4.9,
    # Vết vỡ: một đầu phẳng, hai đầu lệch nhau, hoặc lộ màu nâu đỏ.
    "end_blunt": 0.90,
    "end_diff": 0.50,
    "reddish_a": 0.3,
    # Sỏi, đất: bề mặt nhám, màu đồng đều, xám.
    "stone_L_max": 52.0,
    "stone_texture_rel": 2.5,       # vật ngắn
    "stone_ab_std": 3.6,
    "stone_texture_rel_long": 3.0,  # vật dài như hạt gạo: đòi hỏi chặt hơn
    "stone_ab_std_long": 3.2,
    # Vỏ trấu, thóc: dài hơn hạt gạo xay và vàng.
    "husk_length_mm": 7.2,
    "husk_b": 18.0,
}

# Dấu hiệu Hỏng: (đặc trưng, mốc nhẹ, mốc nặng, mô tả).
# Chỉ xét phần tối hơn hoặc lệch màu; vệt trắng (bạc bụng, phản quang) có ở nhiều hạt
# Tốt nên không tính. Mốc là mức dung hòa giữa ảnh từng hạt và ảnh nhiều hạt.
DEFECT_SIGNS = (
    ("L_low", 0.32, 0.45, "có vùng sẫm"),
    ("stain_ratio", 0.06, 0.12, "vết ố khác màu"),
    ("b_med", 20.0, 23.0, "ngả vàng/xanh"),
    ("texture", 2.2, 2.7, "bề mặt sần"),
)
DEFORMED_SOLIDITY = 0.965  # Viền lõm, sứt mẻ: chỉ là dấu hiệu nhẹ.


def _shape(views: list[dict], key: str) -> float:
    return float(np.mean([v[key] for v in views]))


def _worst(views: list[dict], key: str) -> float:
    return float(np.max([v[key] for v in views]))


def classify(views: list[dict]) -> tuple[str, str]:
    """
    Nhận đặc trưng của một hoặc hai góc chụp cùng một hạt, trả về (nhãn, lý do).
    Hình dạng và màu nền lấy trung bình, dấu hiệu hỏng lấy góc nặng nhất.
    """
    t = THRESHOLDS
    views = [v for v in views if v and np.isfinite(v.get("length_mm", np.nan))]
    if not views:
        return UNKNOWN, "không đo được hạt"

    length = _shape(views, "length_mm")
    is_short = length < t["short_length_mm"]
    suffix = "" if is_short else "_long"
    stone = (
        _shape(views, "texture_rel") >= t["stone_texture_rel" + suffix]
        and _shape(views, "ab_std") <= t["stone_ab_std" + suffix]
        and _shape(views, "L_mean") <= t["stone_L_max"]
    )
    if is_short:
        if _shape(views, "a_mean") >= t["reddish_a"]:
            return "Vỡ", f"ngắn {length:.1f} mm, lộ màu nâu đỏ"
        if _shape(views, "end_blunt") >= t["end_blunt"] or _shape(views, "end_diff") >= t["end_diff"]:
            return "Vỡ", f"ngắn {length:.1f} mm, đầu bị cắt phẳng"
        if stone:
            return "Tạp chất", "ngắn, tối, màu đều, bề mặt nhám"
        return "Vỡ", f"ngắn {length:.1f} mm"
    if stone:
        return "Tạp chất", "tối, màu đều, bề mặt nhám"

    if length >= t["husk_length_mm"] and _shape(views, "b_med") >= t["husk_b"]:
        return "Tạp chất", f"dài {length:.1f} mm và vàng như vỏ trấu"

    strong, weak = [], []
    for key, lo, hi, text in DEFECT_SIGNS:
        value = _worst(views, key)
        if value >= hi:
            strong.append(text)
        elif value >= lo:
            weak.append(text)
    if min(v["solidity"] for v in views) <= DEFORMED_SOLIDITY:
        weak.append("viền méo")
    if strong or len(weak) >= 2:
        return "Hỏng", ", ".join(strong + weak)
    return "Tốt", "đủ dài, không có dấu hiệu hỏng"
