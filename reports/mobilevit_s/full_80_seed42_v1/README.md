# MobileViT-S trên dữ liệu ROI gộp

Lượt `full_80_seed42_v1` đã chạy đủ **80 epoch** trên Google Colab với Tesla T4.
**Epoch 65** đạt Macro-F1 validation **96,49%** và được chọn để đánh giá trên các tập test.
Đây là kết quả của **một seed (42)**. Khi so sánh bốn model, hãy dùng cùng seed, tập dữ liệu và tiêu chí chọn checkpoint.

[Tải best.pth · epoch 65](https://github.com/lemonsodacute/vision-attention-ml/releases/download/mobilevit-s-seed42-80ep/best.pth)
· [Tải last.pth · epoch 80](https://github.com/lemonsodacute/vision-attention-ml/releases/download/mobilevit-s-seed42-80ep/last.pth)
· [Bảng điểm CSV](metrics.csv)
· [Kết quả theo lớp](evaluation.json)

## Kết quả của checkpoint tốt nhất

| Tập | Đúng / Tổng | Accuracy | Macro-F1 | Macro-Precision | Macro-Recall |
|---|---:|---:|---:|---:|---:|
| Validation | 330 / 342 | 96,49% | 96,49% | 96,51% | 96,49% |
| NEU sạch | 357 / 360 | 99,17% | 99,17% | 99,19% | 99,17% |
| Enriched | 182 / 210 | 86,67% | 86,36% | 86,33% | 86,67% |
| Nhòe chuyển động | 491 / 720 | 68,19% | 64,17% | 78,77% | 68,19% |
| Chói sáng | 354 / 360 | 98,33% | 98,34% | 98,36% | 98,33% |

Ảnh nhòe là trường hợp khó nhất. Trong 120 ảnh nhòe thuộc lớp `crazing`, model nhận đúng 7 ảnh,
nhầm 79 ảnh thành `rolled-in_scale` và 34 ảnh thành `pitted_surface`. Recall của lớp này chỉ đạt 5,83%.

Tập enriched gồm 140 ROI từ Severstal và 70 ảnh X-SDD. Hai mức nhòe 7 px và 11 px
cùng hiệu ứng chói được tạo từ 360 ảnh NEU sạch. Vì các tập này dùng chung ảnh gốc,
mỗi điều kiện được báo cáo riêng.

## Điều kiện thí nghiệm

- Khởi tạo từ đầu với `pretrained=False`, 6 lớp, ảnh 224 × 224, `fusion_3ch`, batch 16 và dropout 0,2. Lượt Colab độc lập với lượt Windows bị gián đoạn do lỗi GPU.
- Dùng [manifest đã khóa](../../../data/processed/manifests/MANIFEST_LOCK.json) của pipeline gộp. Từ 1.938 ROI train gốc, bộ train sau tăng cường có 6.600 ảnh. Mean và std được tính trên tập train. [Biên bản kiểm tra dữ liệu](run.json) ghi nhận 11 tệp CSV khớp và 0 trường hợp trùng nguồn giữa các phần chia độc lập.
- AdamW với learning rate 0,001 và weight decay 0,0005. `LambdaLR` tăng tuyến tính trong 5 epoch rồi giảm theo cosine về 0,00001. Huấn luyện dùng AMP FP16 và cross-entropy với label smoothing 0,05.
- Chọn theo Macro-F1 validation. Khi chênh lệch không quá 0,00001 trên thang 0–1, ưu tiên validation loss thấp hơn. Chỉ đánh giá test sau khi hoàn tất 80 epoch.

[Mã huấn luyện affba97](https://github.com/lemonsodacute/vision-attention-ml/tree/affba9708b71186189ecb68cd4c676d14f3a2d12)
· [Notebook Colab](https://colab.research.google.com/github/lemonsodacute/vision-attention-ml/blob/37ab2956f62ef0124e08ebc061258b09b9ff4383/notebooks/03_Train_MobileViT_S.ipynb)
· [Cấu hình và chuẩn hóa](config.json)
· [Lịch sử 80 epoch](history.json)
· [Hướng dẫn chạy](../../../docs/MOBILEVIT_S_COLAB.md)

## Kiểm tra và sử dụng

Hai checkpoint nằm trong [GitHub Release](https://github.com/lemonsodacute/vision-attention-ml/releases/tag/mobilevit-s-seed42-80ep).
Dùng `best.pth` để suy luận. Tệp `last.pth` lưu trạng thái cuối epoch 80, gồm cả
AdamW, scheduler, AMP scaler, RNG, bộ sinh DataLoader, lịch sử và bản sao checkpoint tốt nhất.
Đã đối chiếu cả 311 tensor của bản sao với `best.pth`, kiểm tra lịch learning rate qua 80 epoch
và tính lại các chỉ số từ 5 ma trận nhầm lẫn.

Lần kiểm tra độc lập trên CPU dùng PyTorch 2.6.0 và OpenCV 5.1.0, đọc từng batch 8 ảnh
với thông số chuẩn hóa từ `best.pth`. Cả 5 ma trận nhầm lẫn trên tổng cộng 1.992 lượt ảnh
đều khớp từng ô với kết quả Colab. [SHA256SUMS](SHA256SUMS) chứa mã kiểm tra của 10 tệp gốc.

Để đánh giá lại, chuẩn bị dữ liệu theo [hướng dẫn của repo](../../../README.md#local-training),
tải `best.pth` vào thư mục gốc của repo rồi chạy lệnh sau.

```bash
python scripts/run_mobilevit.py --evaluate-only best.pth
```

## Biểu đồ

![Loss của train và validation cùng Macro-F1 validation theo epoch](curves.png)

![Ma trận nhầm lẫn trên NEU sạch và tập enriched](confusion_clean.png)

![Ma trận nhầm lẫn trên ảnh nhòe và ảnh chói](confusion_stress.png)
