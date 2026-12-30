# Kiểm định hạt gạo bằng xử lý ảnh

Chương trình tách từng hạt gạo xay trên nền đen, đo kích thước theo mm và xếp vào **Tốt, Vỡ, Hỏng** hoặc **Tạp chất**. Chỉ dùng xử lý ảnh cổ điển và luật if-else, **không dùng học máy**.

## Cách chạy

```bash
pip install -r requirements.txt
streamlit run app.py
python -m unittest discover -s tests
```

App chạy được ngay với 8 ảnh trong `samples/`, không cần tải dữ liệu.

Để chạy lại đánh giá, tải [rice.zip](https://doi.org/10.6084/m9.figshare.22987292.v3) và [GrainSet-raw.zip](https://doi.org/10.6084/m9.figshare.24137472.v1) vào `data/` (khoảng 6 GB, không cần giải nén):

```bash
python scripts/extract_features.py train --per-code 1000
python scripts/plot_histograms.py
python scripts/extract_features.py test
python evaluate.py single
python evaluate.py batch
python scripts/make_figures.py
```

## Các bước xử lý

1. **Phân ngưỡng:** làm mờ Gaussian, Otsu trên kênh sáng nhất, Opening, lấp lỗ (`src/segmentation.py`).
2. **Tách hạt dính:** Watershed trên khoảng cách tới biên.
3. **Đo đặc trưng:** chiều dài, rộng (mm), độ phẳng hai đầu, màu Lab, vùng sẫm, vết ố, độ nhám (`src/features.py`).
4. **Phân loại:** luật if-else (`src/rules.py`), mỗi hạt kèm lý do.

| Thứ tự | Nhãn | Điều kiện |
|---|---|---|
| 1 | Vỡ | Ngắn dưới 4,9 mm và không giống sỏi đất |
| 2 | Tạp chất (sỏi đất) | Tối, màu đều, bề mặt nhám |
| 3 | Tạp chất (vỏ trấu) | Dài từ 7,2 mm và ngả vàng (b từ 18) |
| 4 | Hỏng | 1 dấu hiệu nặng hoặc 2 dấu hiệu nhẹ: vùng sẫm, vết ố khác màu, ngả vàng/xanh, bề mặt sần; viền méo chỉ tính là dấu hiệu nhẹ |
| 5 | Tốt | Còn lại |

Vệt trắng (bạc bụng, phản quang) có ở nhiều hạt Tốt nên không bị tính là hỏng.

**Chọn ngưỡng:** xem biểu đồ (`results/histograms_train.png`) và phân vị, rồi so một số mức ngưỡng trên phần "chọn" gồm một nửa của 8.000 hạt tập train và một phần ảnh nhiều hạt. Phần "chấm" còn lại và tập **test** không dùng để chọn ngưỡng (`src/splits.py`).

## Dữ liệu

[GrainSet](https://doi.org/10.1038/s41597-023-02660-8) (Scientific Data, 2023), giấy phép CC BY-NC-SA 4.0. Ảnh trong `samples/` lấy từ GrainSet-raw. Gộp nhãn: NOR → Tốt; BN → Vỡ; IM → Tạp chất; nấm, nảy mầm, mốc, sâu mọt, chưa chín → Hỏng.

## Kết quả

**Tách hạt**

| Dữ liệu | Kết quả |
|---|---|
| Tập test, 6.200 góc chụp | IoU 0,948; Dice 0,973 |
| 48 ảnh nhiều hạt, 8.686 hạt | Recall 95,9%; precision 98,0%; đếm lệch 3,9 hạt/ảnh (mỗi ảnh khoảng 180 hạt) |

**Phân loại**

| | Tập test, hai góc chụp (3.100 hạt) | Tập test, một góc chụp | Ảnh nhiều hạt, phần chấm, một góc (4.566 hạt) |
|---|---|---|---|
| Accuracy | 84,8% | 85,7% | 74,6% |
| Recall trung bình 4 nhãn | 85,3% | 82,4% | 77,2% |
| Recall Tốt | 85,3% | 91,8% | 72,8% |
| Recall Vỡ | 91,3% | 90,7% | 88,8% |
| Recall Hỏng | 83,2% | 71,3% | 74,6% |
| Recall Tạp chất | 81,5% | 76,0% | 72,9% |

So với bộ luật đầu tiên, trên cùng dữ liệu:

| | Test, hai góc: cũ → mới | Ảnh nhiều hạt, phần chấm: cũ → mới |
|---|---|---|
| Accuracy | 79,6% → 84,8% | 69,3% → 74,6% |
| Recall Tốt | 74,7% → 85,3% | 58,0% → 72,8% |
| Recall Hỏng | 90,0% → 83,2% | 80,5% → 74,6% |
| Recall Tạp chất | 81,5% → 81,5% | 5,1% → 72,9% |

![Bảng nhầm lẫn](results/confusion.png)

## Hạn chế

- **Vẫn còn hạt Tốt bị báo Hỏng** (15% trên tập test, 26% trên ảnh nhiều hạt), và luật mới bỏ sót hạt Hỏng nhiều hơn luật đầu tiên. Hai lỗi này đánh đổi nhau: nới ngưỡng thì bớt báo nhầm nhưng bỏ sót nhiều hơn.
- **Nảy mầm và sâu mọt khó nhận nhất trên ảnh nhiều hạt** (49% và 39% được xếp đúng là Hỏng), vì mỗi hạt chỉ thấy một mặt.
- **Điểm nhận vỏ trấu có thể cao hơn thực tế.** GrainSet chỉ có một lần chụp vỏ trấu (2 ảnh), nên phần chọn và phần chấm là hai nửa của cùng các ảnh đó. Phần chấm có 59 vật; trong 104 vật bị xếp là Tạp chất chỉ 43 đúng.
- **Tập test đã được chấm hai lần**, mỗi bộ luật một lần. Ngưỡng không chỉnh theo test, nhưng đây không còn là lần chấm đầu tiên.
- **Hạt nhiễm nấm trong ảnh từng hạt dài khác thường** so với mọi nhãn khác, nhưng trong ảnh nhiều hạt thì không. Vì vậy chương trình cố ý không dùng "hạt dài" làm dấu hiệu Hỏng, dù dùng thì điểm trên ảnh từng hạt nhiều khả năng cao hơn.
- **Khung vị trí trong XML của GrainSet-raw bị lệch** (tới 58 px theo chiều dọc). `evaluate.py` bù một độ dịch chung cho mỗi ảnh trước khi so.
- **Chỉ đúng với gạo xay chụp bằng máy GrainSet** (khoảng 860 dpi, nền đen). Chưa kiểm tra trên gạo trắng hoặc ảnh điện thoại.
