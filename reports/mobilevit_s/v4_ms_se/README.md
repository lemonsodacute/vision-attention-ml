# MobileViT-S V4 · Đa tỉ lệ và SE

[Notebook có sẵn kết quả](../../../notebooks/06_Train_MobileViT_S_V4_Kaggle_BaoCao.ipynb) · [Tải báo cáo HTML](https://raw.githubusercontent.com/lemonsodacute/vision-attention-ml/codex/mobilevit-s-ablation/reports/mobilevit_s/v4_ms_se/Bao_cao_MobileViT_S_V4.html) · [Phân tích theo lớp](analysis.md) · [Đầu ra Kaggle riêng tư](https://www.kaggle.com/code/chuanhlnguyn/mobilevit-s-v4-3-seeds-x-80-epochs/output?scriptVersionId=383235447)

Tải tệp HTML về và mở trong trình duyệt để xem ngoại tuyến. Báo cáo có bảng so sánh với V1, ma trận nhầm lẫn, Grad-CAM, t-SNE, ROC và Precision–Recall. Notebook mặc định dùng `VIEW`. Để chạy độc lập từ đầu trên Kaggle, gắn `roi224-v1.0.0.zip`, chọn `TRAIN`, GPU T4 và bật Internet để cài các thư viện. Chế độ `RESUME` cần thư mục kết quả chứa các tệp `seed*/last.pth`. Chế độ `REPORT` cần đầu ra Kaggle đã có `handoff/` và `all_epochs.json`. Chỉ chọn checkpoint bằng validation.

## Kết quả thực nghiệm

Mỗi lần chạy dùng 6.600 ảnh train, 342 ảnh validation, batch vật lý 32, AMP FP16 và 80 epoch. Không seed nào dùng gradient accumulation. Các ô bên dưới là Macro-F1 (%) trung bình ± độ lệch chuẩn mẫu của ba seed. Chênh lệch tính từ số chưa làm tròn.

| Tập | V1 | V4 | V4 − V1 (điểm phần trăm) |
|---|---:|---:|---:|
| Validation | 96,01 ± 0,34 | 96,39 ± 0,62 | +0,38 |
| NEU Clean | 98,70 ± 0,34 | 98,71 ± 0,42 | +0,01 |
| Enriched | 80,04 ± 2,06 | 86,23 ± 1,12 | +6,19 |
| Nhòe 7 px | 60,51 ± 4,76 | 61,57 ± 3,80 | +1,06 |
| Nhòe 11 px | 47,19 ± 6,60 | 44,31 ± 3,23 | −2,88 |
| Nhòe gộp | 53,97 ± 5,56 | 53,25 ± 3,59 | −0,72 |
| Chói | 94,81 ± 0,53 | 95,32 ± 1,94 | +0,51 |

Mức tăng Enriched xuất hiện ở cả ba seed, lần lượt là 4,41, 7,89 và 6,26 điểm. F1 của lớp `pitted_surface` tăng từ 62,77% lên 79,16%. Khi nhòe 11 px, F1 của `patches` giảm từ 43,24% xuống 20,79%, còn `crazing` đạt 0,00%. V4 thay đổi đồng thời nhánh đa tỉ lệ và SE nên chưa thể xác định tác động riêng của từng thành phần. Các tập nhòe và chói sinh từ cùng ảnh NEU, do đó không cộng gộp sáu tập để xếp hạng.

## Checkpoint và truy xuất

| Seed | Epoch chọn | Macro-F1 validation | Nền tảng huấn luyện | Trọng số |
|---|---:|---:|---|---|
| 42 | 38 | 95,88% | Colab 1–80 | [seed42](../../../checkpoints/mobilevit_s_ms_se_seed42.pth) |
| 123 | 58 | 97,08% | Colab 1–72, Kaggle 73–80 | [seed123](../../../checkpoints/mobilevit_s_ms_se_seed123.pth) |
| 2026 | 73 | 96,20% | Kaggle 1–80 | [seed2026](../../../checkpoints/mobilevit_s_ms_se_seed2026.pth) |

Mã huấn luyện được khóa tại [720c8cd](https://github.com/lemonsodacute/vision-attention-ml/tree/720c8cd4bfb916041e3d8418905500a202418869). Môi trường Kaggle trong [environment.json](environment.json) là nơi xác minh lại cả ba seed và đánh giá. [transfer.json](transfer.json) ghi mốc chuyển từ Colab. Cả hai dùng Tesla T4, torch 2.14.1+cu130, timm 1.0.32 và OpenCV 4.14.0. THOP trả về MACs (G). Tham số trong bảng so sánh dùng số đếm của THOP.

- [all_epochs.json](all_epochs.json) ghi đủ 240 dòng. [epochs_json.zip](epochs_json.zip) chứa từng tệp riêng và thông tin mỗi seed. Accuracy và F1 trong lịch sử theo thang 0–1. Chỉ số đánh giá theo thang 0–100.
- [metrics_by_seed.csv](metrics_by_seed.csv) có 21 dòng theo seed và tập. [summary.csv](summary.csv) giữ số liệu tổng hợp chưa làm tròn. [vs_v1.csv](vs_v1.csv) đối chiếu theo cặp seed.
- [Mã V4](../../../src/models/mobilevit_s_variants.py) kế thừa [MobileViT-S](../../../src/models/mobilevit_s.py). Trọng số V4 cần đúng biến thể `mobilevit_s_ms_se`.

```python
import torch
from src.models.factory import build_model

for seed in (42, 123, 2026):
    p = f"checkpoints/mobilevit_s_ms_se_seed{seed}.pth"
    saved = torch.load(p, map_location="cpu", weights_only=True)
    model = build_model(saved["model_name"], **saved["model_kwargs"]).eval()
    model.load_state_dict(saved["model_state_dict"], strict=True)
    with torch.inference_mode():
        x = torch.zeros(2, 3, 224, 224)
        assert model(x).shape == (2, 6)
        assert model.extract_features(x).shape == (2, 640)
```
