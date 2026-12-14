# MobileViT-S · Ba seed trên Google Colab T4

**[Mở báo cáo trong Colab](https://colab.research.google.com/github/lemonsodacute/vision-attention-ml/blob/codex/mobilevit-s-colab/notebooks/04_Results_MobileViT_S.ipynb)** · Xem bảng điểm, lịch sử 80 epoch và ma trận nhầm lẫn từng seed mà không cần chạy lại.

**Đã hoàn tất 240/240 epoch** với batch vật lý 32 và AMP FP16. Cả ba model khởi tạo
ngẫu nhiên và dùng cùng bộ ROI 224 × 224 với đầu vào `fusion_3ch`.
Lượt thử batch 16 được [lưu riêng](../full_80_seed42_v1/).

**[Tải gói bàn giao gồm ba checkpoint, lịch sử, mã nguồn và báo cáo](https://github.com/lemonsodacute/vision-attention-ml/releases/download/mobilevit-s-bs32-3seeds-80ep/mobilevit_s_bs32.zip)**

[Phân tích MobileViT-S](analysis.md) · [Từng seed](metrics.csv) · [Trung bình và độ lệch chuẩn](summary.csv) · [Môi trường](environment.json)

## Checkpoint được chọn trên validation

| Seed | Đã chạy | Epoch tốt nhất | Macro-F1 validation | Trọng số | Lịch sử | Đánh giá |
|---:|---:|---:|---:|---|---|---|
| 42 | 80/80 | 36 | 96,21% | [Tải .pth](https://github.com/lemonsodacute/vision-attention-ml/releases/download/mobilevit-s-bs32-3seeds-80ep/mobilevit_s_seed42.pth) | [JSON](mobilevit_s_seed42_history.json) | [JSON](mobilevit_s_seed42_evaluation.json) |
| 123 | 80/80 | 16 | 96,19% | [Tải .pth](https://github.com/lemonsodacute/vision-attention-ml/releases/download/mobilevit-s-bs32-3seeds-80ep/mobilevit_s_seed123.pth) | [JSON](mobilevit_s_seed123_history.json) | [JSON](mobilevit_s_seed123_evaluation.json) |
| 2026 | 80/80 | 20 | 95,62% | [Tải .pth](https://github.com/lemonsodacute/vision-attention-ml/releases/download/mobilevit-s-bs32-3seeds-80ep/mobilevit_s_seed2026.pth) | [JSON](mobilevit_s_seed2026_history.json) | [JSON](mobilevit_s_seed2026_evaluation.json) |

Mỗi lượt dùng 6.600 ảnh train sau tăng cường từ 1.938 ROI gốc và 342 ảnh validation.
Seed 123 bị gián đoạn sau epoch 34. Phiên T4 mới khôi phục `last.pth` và tiếp tục từ epoch 35.
Không seed nào cần tích lũy gradient. Chỉ sau khi cả ba lượt kết thúc, script mới dùng
checkpoint đã chọn theo validation để đánh giá test.

![Loss và Macro-F1 validation của cả ba seed](validation.png)

## Kết quả trên sáu tập test

Các cột thể hiện trung bình ± độ lệch chuẩn mẫu giữa ba seed. Mỗi seed dùng cùng tập ảnh.

| Tập test | Số ảnh mỗi seed | Accuracy (%) | Macro-F1 (%) |
|---|---:|---:|---:|
| NEU sạch | 360 | 98,70 ± 0,32 | 98,70 ± 0,34 |
| Enriched | 210 | 80,32 ± 1,92 | 80,04 ± 2,06 |
| Nhòe 7 px | 360 | 66,39 ± 3,89 | 60,51 ± 4,76 |
| Nhòe 11 px | 360 | 52,78 ± 6,03 | 47,19 ± 6,60 |
| Nhòe gộp | 720 | 59,58 ± 4,93 | 53,97 ± 5,56 |
| Chói | 360 | 94,81 ± 0,58 | 94,81 ± 0,53 |

Nhòe gộp dùng toàn bộ dự đoán ở cả hai mức nhòe để tính F1. Tập nhòe và chói được tạo
từ NEU sạch, nên sáu dòng này không phải sáu phép đo độc lập.

![F1 từng lớp trên sáu tập ảnh](class_f1.png)

### Những lỗi cần chú ý

- **NEU sạch và chói.** F1 của cả sáu lớp đều vượt 97% trên NEU sạch và 92% khi chói.
  Macro-F1 giảm 3,88 điểm phần trăm khi thêm chói.
- **Enriched.** Tập này gồm 140 ROI Severstal và 70 ảnh X-SDD. Điểm giảm tập trung ở
  `pitted_surface` (62,77%) và `scratches` (66,38%). Trong 105 lượt đánh giá `pitted_surface`,
  23 lượt bị nhận nhầm thành `crazing` và 19 lượt thành `scratches`.
- **Nhòe chuyển động.** F1 của `crazing` giảm từ 98,91% trên NEU sạch xuống 3,24% ở 7 px
  và 1,09% ở 11 px. Ở 11 px, ba seed nhận đúng 1/180 lượt, nhầm 136 lượt thành
  `rolled-in_scale`, 40 lượt thành `pitted_surface` và 3 lượt thành `patches`.
  Model nhận đúng 179/180 lượt `inclusion` nhưng cũng gán nhầm 120 lượt `pitted_surface`
  thành `inclusion`, khiến precision của lớp này giảm. `scratches` giữ F1 cao nhất ở 11 px (89,42%).

## Đối chiếu và sử dụng

- [Mã huấn luyện e27c1d5](https://github.com/lemonsodacute/vision-attention-ml/tree/e27c1d5ed98e5ef1eea6bf82fc20b2329ba2665c) · [Model](../../../src/models/mobilevit_s.py) · [Cấu hình](../../../configs/mobilevit_s.yaml) · [Hướng dẫn nạp và chạy](../../../docs/MOBILEVIT_S_COLAB.md)
- Môi trường train dùng PyTorch `2.14.1+cu130`, CUDA 13.0 và `timm==1.0.32`.
  Nạp khóa `model_state_dict` với `strict=True`. Mỗi tệp đã qua kiểm tra đầu vào
  `(2, 3, 224, 224)`, logits `(2, 6)` và `extract_features` trả `(2, 640)`.
- Đã đối chiếu lịch learning rate, tiêu chí chọn epoch, 21 ma trận nhầm lẫn và chỉ số từng lớp.
  Lần đánh giá độc lập trên CPU với 360 ảnh nhòe 11 px cho từng checkpoint khớp cả ba ma trận.
- [SHA256SUMS](SHA256SUMS) áp dụng cho nội dung ZIP sau khi giải nén. SHA-256 của ZIP gốc là
  `1d037b219c5a6479d4086a329ace067645c5b315cfb5dd4c5fbde779eb9b7c1e`.
