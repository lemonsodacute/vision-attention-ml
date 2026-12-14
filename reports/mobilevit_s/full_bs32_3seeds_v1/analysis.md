# MobileViT-S trên sáu lớp khuyết tật bề mặt thép

Các khối MV2 mở rộng số kênh, dùng tích chập theo từng kênh để nhận dạng kết cấu cục bộ
rồi chiếu về số kênh thấp hơn. Trong khối MobileViT, tích chập 3 × 3 và 1 × 1 tạo bản đồ
đặc trưng. Unfold gom các vị trí có cùng tọa độ tương đối trong các mảnh 2 × 2 thành
chuỗi. Transformer dùng self-attention trên từng chuỗi để liên hệ các vùng xa nhau.
Fold khôi phục bố cục không gian. Khối ghép kết quả với đặc trưng đầu vào và dùng
tích chập để kết hợp thông tin cục bộ với ngữ cảnh toàn ảnh. Sau pooling, vector
640 chiều đi vào bộ phân loại sáu lớp.

Mỗi seed khởi tạo ngẫu nhiên và học 80 epoch trên 6.600 ảnh sau tăng cường từ 1.938 ROI
gốc. Ba kênh gồm ảnh xám, CLAHE và độ lớn gradient Sobel. Cả ba lượt dùng batch vật lý 32. Các cặp seed → epoch
được chọn theo Macro-F1 validation là 42 → 36, 123 → 16, 2026 → 20. Bảng ghi trung bình ± độ lệch chuẩn mẫu
trên cùng các tập ảnh qua ba seed. Độ lệch chuẩn phản ánh biến thiên giữa lần huấn luyện.

| Tập test | Accuracy (%) | Macro-F1 (%) |
|---|---:|---:|
| NEU sạch | 98.70 ± 0.32 | 98.70 ± 0.34 |
| Enriched | 80.32 ± 1.92 | 80.04 ± 2.06 |
| Nhòe 7 px | 66.39 ± 3.89 | 60.51 ± 4.76 |
| Nhòe 11 px | 52.78 ± 6.03 | 47.19 ± 6.60 |
| Nhòe gộp | 59.58 ± 4.93 | 53.97 ± 5.56 |
| Chói | 94.81 ± 0.58 | 94.81 ± 0.53 |

Macro-F1 cao nhất trên **NEU sạch**, thấp nhất trên **Nhòe 11 px**.
Chênh lệch giữa nhòe gộp và NEU sạch là -44.73 điểm phần trăm.
Khi độ dài nhòe chuyển từ 7 lên 11 px, mức thay đổi là -13.32 điểm.
Nhòe có thể làm mất biên nhỏ trong kênh Sobel. Cần thí nghiệm loại bỏ từng kênh để
xác định mức đóng góp của chúng. Enriched gồm 140 ROI Severstal và 70 ảnh X-SDD.
Nhòe và chói được tạo từ cùng 360 ảnh NEU sạch. Nhòe gộp chứa cả hai mức nhòe,
nên không lấy trung bình chung sáu dòng để xếp hạng.

## Lỗi từng lớp trên tập Nhòe 11 px

Cột cuối đếm số dự đoán sai sang lớp phổ biến nhất trên tổng lượt dự đoán của lớp thật
qua cả ba seed. Mỗi ảnh được đánh giá ba lần.

| Lớp thật | F1 trung bình (%) | Nhầm nhiều nhất | Lượt nhầm / tổng lượt |
|---|---:|---|---:|
| crazing | 1.09 | rolled-in_scale | 136 / 180 |
| inclusion | 60.39 | scratches | 1 / 180 |
| patches | 43.24 | pitted_surface | 82 / 180 |
| pitted_surface | 30.66 | inclusion | 120 / 180 |
| rolled-in_scale | 58.37 | inclusion | 44 / 180 |
| scratches | 89.42 | inclusion | 31 / 180 |
