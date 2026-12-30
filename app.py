"""Web app: tách hạt, đo kích thước và phân loại gạo xay bằng luật if-else."""
import io

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src.config import LABELS, MM_PER_PX, ROOT, UNKNOWN
from src.pipeline import analyze_image

COLORS = {"Tốt": (60, 200, 60), "Vỡ": (60, 60, 235), "Hỏng": (0, 165, 255), "Tạp chất": (235, 90, 200), UNKNOWN: (200, 200, 200)}
SAMPLES = ROOT / "samples"
MAX_PIXELS = 40_000_000

st.set_page_config(page_title="Kiểm định hạt gạo", page_icon="🌾", layout="wide")
st.title("🌾 Kiểm định hạt gạo bằng xử lý ảnh")
st.caption("Otsu, hình thái học, Watershed và luật if-else. Không dùng học máy.")


@st.cache_data(show_spinner="Đang tách và đo từng hạt...", max_entries=8)
def run(data: bytes, mm_per_px: float):
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    return bgr, analyze_image(bgr, mm_per_px)


source = st.sidebar.radio("Nguồn ảnh", ("Ảnh mẫu GrainSet", "Tải ảnh lên"))
dpi = 25.4 / MM_PER_PX
if source == "Ảnh mẫu GrainSet":
    files = sorted(SAMPLES.glob("*.jpg"))
    if not files:
        st.error("Thư mục samples/ chưa có ảnh.")
        st.stop()
    data = st.sidebar.selectbox("Chọn ảnh", files, format_func=lambda p: p.stem).read_bytes()
else:
    up = st.sidebar.file_uploader("Ảnh hạt trên nền đen", type=["png", "jpg", "jpeg"])
    dpi = st.sidebar.number_input("Độ phân giải ảnh (dpi)", 50.0, 5000.0, dpi, 10.0,
                                  help="GrainSet khoảng 860 dpi. Sai số này thì chiều dài mm và nhãn Vỡ sẽ sai.")
    st.warning("Ngưỡng được chọn cho gạo xay chụp bằng máy GrainSet. Với ảnh điện thoại hoặc gạo trắng, nhãn không đáng tin.")
    if up is None:
        st.stop()
    data = up.getvalue()
    try:
        w, h = Image.open(io.BytesIO(data)).size
    except Exception:
        st.error("File không phải ảnh hợp lệ.")
        st.stop()
    if w * h > MAX_PIXELS:
        st.error("Ảnh quá lớn (tối đa 40 triệu điểm ảnh).")
        st.stop()

bgr, result = run(data, 25.4 / dpi)
grains = result["grains"]
if not grains:
    st.info("Không tìm thấy hạt nào. Ảnh cần có hạt sáng trên nền đen.")
    st.stop()

df = pd.DataFrame([{k: v for k, v in g.items() if k != "contour"} for g in grains])
counts = df.label.value_counts().reindex([*LABELS, UNKNOWN], fill_value=0)
cols = st.columns(len(counts) + 1)
cols[0].metric("Tổng số hạt", len(df))
for col, (label, n) in zip(cols[1:], counts.items()):
    col.metric(label, int(n), f"{n / len(df):.1%}", delta_color="off")

tab_result, tab_steps, tab_data = st.tabs(["Kết quả", "Các bước xử lý", "Số liệu từng hạt"])
with tab_result:
    vis = bgr.copy()
    t = max(2, round(max(vis.shape) / 1000))
    for g in grains:
        cv2.drawContours(vis, [g["contour"]], -1, COLORS[g["label"]], t)
        cv2.putText(vis, str(g["grain_id"]), (g["x"], g["y"] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.3 * t, COLORS[g["label"]], max(1, t // 2))
    x, y, w, h = cv2.boundingRect(result["mask"])
    vis = vis[max(0, y - 60) : y + h + 60, max(0, x - 60) : x + w + 60]
    st.image(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB), caption="Xanh lá: Tốt · Đỏ: Vỡ · Cam: Hỏng · Hồng: Tạp chất · Xám: Không xác định")
    st.bar_chart(counts)
with tab_steps:
    a, b, c = st.columns(3)
    a.image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), caption="Ảnh gốc")
    b.image(result["mask"], caption="Otsu + hình thái học")
    c.image((result["labels"] * 47 % 200 + 55 * (result["labels"] > 0)).astype(np.uint8), caption="Watershed: mỗi hạt một mức xám")
with tab_data:
    show = st.multiselect("Lọc nhãn", list(counts.index), default=list(counts.index))
    st.dataframe(df[df.label.isin(show)].round(3), hide_index=True)
    st.download_button("Tải CSV", df.to_csv(index=False).encode("utf-8-sig"), "ket_qua.csv", "text/csv")
