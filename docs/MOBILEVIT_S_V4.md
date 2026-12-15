# MobileViT-S V4 · Kiểm tra tác động của đa tỉ lệ và SE

[Mở notebook 05](https://colab.research.google.com/github/lemonsodacute/vision-attention-ml/blob/codex/mobilevit-s-ablation/notebooks/05_MobileViT_S_V4.ipynb) · [Kết quả V1](../reports/mobilevit_s/full_bs32_3seeds_v1/) · [Mã biến thể](../src/models/mobilevit_s_variants.py)

V1, V2, V3 và V4 là tên thí nghiệm nội bộ của nhóm. Cả bốn cùng dùng MobileViT-S từ `timm==1.0.32` và khởi tạo ngẫu nhiên. Notebook 05 chỉ chạy V4. V2 và V3 là hai cấu hình để tách ảnh hưởng của từng thay đổi khi có đủ tài nguyên.

| Bản | Khối sau fusion | Số tham số | MACs (G) theo THOP |
|---|---|---:|---:|
| V1 | Nguyên bản | 4.941.478 | 1,42021 |
| V2 | SE | 4.954.710 | 1,42033 |
| V3 | Nhánh dư đa tỉ lệ | 5.007.270 | 1,43644 |
| V4 | Nhánh dư đa tỉ lệ rồi SE | 5.020.502 | 1,43657 |

Đếm tham số bằng `sum(p.numel() for p in model.parameters())`. THOP đo một đầu vào (1, 3, 224, 224) theo các toán tử được hỗ trợ. Một số phép nhân trong attention có thể không được tính. Tên trường cũ `flops_g` của V1 chứa kết quả MACs của THOP chia cho 1e9. Các báo cáo mới dùng `macs_g`.

## Giả thuyết và giới hạn

Sau ba khối MobileViT ở tầng 3, 4, 5 (96, 128, 160 kênh), nhánh dư cộng hai tích chập depthwise 3 × 3 và 5 × 5 rồi chuẩn hóa, kích hoạt SiLU, chiếu 1 × 1 và chuẩn hóa trước khi cộng với đầu vào. Hai kích thước giúp khai thác cả vết nhỏ và vùng kết cấu rộng hơn. [SE](https://openaccess.thecvf.com/content_cvpr_2018/html/Hu_Squeeze-and-Excitation_Networks_CVPR_2018_paper.html) lấy trung bình không gian, giảm số kênh 8 lần, dùng ReLU rồi mở rộng và sigmoid để điều chỉnh từng kênh theo ảnh. Tầng cuối và vector 640 chiều giữ nguyên.

Trên V1, nhòe 11 px làm F1 của lớp crazing giảm mạnh. Đây là động cơ thử kiến trúc mới. SE có thể làm yếu tín hiệu rất cục bộ và không khôi phục được chi tiết đã mất. V1 và V4 chỉ đo được tác dụng kết hợp. Vì nhóm đã xem kết quả V1 trên các tập test, nên xem so sánh này là thăm dò. Cần một tập độc lập mới để xác nhận khả năng tổng quát hóa.

## Chạy và khôi phục

1. Bật T4 trong Colab và chạy toàn bộ notebook 05 với `CACHE_ONLY=False`, `ACTION="sweep"`. Cho phép kết nối Drive. Mỗi lần chỉ dùng một phiên ghi vào thư mục này.
2. Mã nguồn của lượt đầu được khóa bằng commit, lưu cùng mã SHA-256 trong `MyDrive/HMUD/mobilevit_s/ablation_bs32_v1/cache/`. Hai wheel timm, thop và ZIP ROI được kiểm tra mã băm. Các thư viện nền dùng từ Colab. Tên ảnh, nhãn, manifest, chuẩn hóa train, seed 42 / 123 / 2026 và [cấu hình](../configs/mobilevit_s.yaml) như V1.
3. Khi thấy thông báo cache sẵn sàng, các phiên tiếp theo có thể dùng `CACHE_ONLY=True`. Chế độ này không tải mã, ROI hoặc wheel từ bên ngoài. Nếu thiếu tệp, notebook dừng. [Colab](https://research.google.com/colaboratory/faq.html) và Drive vẫn cần kết nối mạng. Máy ảo có thể dừng khi ngắt phiên.
4. Chạy lại sau khi mất phiên trên cùng Drive. Bước thử dùng thư mục riêng. Mỗi seed khôi phục từ `v4/seed{seed}/last.pth` đã lưu cuối epoch. Lượt chính dùng 80 epoch mỗi seed, chọn checkpoint theo validation và chấm test sau khi đủ cả ba. Nếu bị ngắt ở bước xuất báo cáo, chọn `evaluate` khi đã lưu trọn ba lượt.
5. Mở `v4/handoff/vs_v1.csv` để xem chênh lệch theo cặp seed và tập ảnh. Các giá trị dương là mức tăng tính theo điểm phần trăm. Không cộng gộp sáu tập test vì các tập nhòe và chói dùng lại ảnh NEU sạch. Tệp bàn giao là `v4/mobilevit_s_ms_se_bs32.zip`.

## Kiểm tra trên máy cá nhân không có Internet

Tại thư mục repo đã cài phụ thuộc, với ảnh đã xử lý như V1, lệnh sau chỉ chạy 2 batch mỗi epoch, batch 2 trên CPU, không tải tệp hay chấm test. Dùng thư mục mới cho mỗi lần chạy.

```powershell
$env:CUDA_VISIBLE_DEVICES='-1'
$env:HF_HUB_OFFLINE='1'
.\.venv\Scripts\python.exe scripts/mobilevit_colab.py smoke --variant v4 --cpu-smoke --run-dir tmp_check_v4
```

Nếu chưa có ảnh xử lý nhưng đã có ZIP gốc, dùng `python scripts/prepare_mobilevit_data.py --offline --archive data/raw/roi224-v1.0.0.zip` trong bản sao dự án để dựng lại trước khi chạy. Máy 8 GB chỉ nên dùng cho bước kiểm tra ngắn.
