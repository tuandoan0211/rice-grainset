"""Đường dẫn, nhãn và hằng số chung."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
RICE_ZIP = DATA / "rice.zip"
RAW_ZIP = DATA / "GrainSet-raw.zip"

# Máy chụp GrainSet có độ phân giải cố định khoảng 860 dpi.
MM_PER_PX = 25.4 / 860

LABELS = ("Tốt", "Vỡ", "Hỏng", "Tạp chất")
UNKNOWN = "Không xác định"

# Mã nhãn của GrainSet -> nhãn của đồ án.
CODE_TO_LABEL = {
    "NOR": "Tốt",
    "BN": "Vỡ",
    "IM": "Tạp chất",
    "F&S": "Hỏng",  # nhiễm nấm Fusarium, lép
    "SD": "Hỏng",   # nảy mầm
    "MY": "Hỏng",   # mốc
    "AP": "Hỏng",   # sâu mọt
    "UN": "Hỏng",   # chưa chín
}
