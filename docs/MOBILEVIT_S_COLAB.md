# MobileViT-S · ba seed trên Google Colab T4

[Mở notebook](https://colab.research.google.com/github/lemonsodacute/vision-attention-ml/blob/codex/mobilevit-s-colab/notebooks/03_Train_MobileViT_S.ipynb) · [Cấu hình](../configs/mobilevit_s.yaml) · [Mã model](../src/models/mobilevit_s.py)

## Chạy và khôi phục

1. Chọn **Runtime → Change runtime type → T4 GPU** rồi **Run all**. Cho phép kết nối Google Drive. Mỗi thư mục chỉ dùng một runtime.
2. Thư mục chính là `MyDrive/HMUD/mobilevit_s/full_bs32_3seeds_v1/`. Lượt mới lấy HEAD của nhánh `codex/mobilevit-s-colab` rồi lưu SHA vào `commit.txt`. Nếu mất kết nối, chạy lại toàn bộ trên cùng Drive. Notebook khôi phục đúng commit, kiểm tra cấu hình và tiếp tục sau epoch đã lưu của mỗi seed.
3. Notebook tải [roi224-v1.0.0.zip](https://github.com/codebypython/vision-attention-ml/releases/tag/v1.0.0), xác minh SHA-256, 11 manifest và 11.239 ảnh. Nếu GitHub giới hạn tải, có thể đặt ZIP gốc ở `MyDrive/HMUD/mobilevit_s/roi224-v1.0.0.zip`. Chỉ trên Colab, cache ảnh uint8 trong RAM máy chủ để giảm thời gian biến đổi ảnh.
4. Bước 7 kiểm tra hai epoch rút gọn trong thư mục smoke riêng. Bước 8 mặc định `sweep`, tự chạy lần lượt 42, 123 và 2026, bỏ qua các epoch đã xong. Chọn `skip` để chỉ thử, hoặc `evaluate` để chỉ xuất lại sau khi có đủ ba seed. Không dùng lại lượt batch 16.
5. Từng thư mục seed lưu `last.pth` đầy đủ, `best.pth`, cấu hình và lịch sử sau từng epoch. Khi ngắt giữa epoch, phần chưa lưu chạy lại từ đầu epoch. Mỗi seed chọn model theo Macro-F1 validation, ưu tiên loss thấp hơn nếu chênh lệch F1 không quá 0,00001. Test chỉ bắt đầu sau khi đủ cả ba lượt 80 epoch.

## Điều kiện và gói bàn giao

- Khởi tạo ngẫu nhiên, 224 × 224, `fusion_3ch`, 6 lớp. 6.600 ảnh train sau tăng cường, chuẩn hóa theo tập train. AdamW, LR 0,001, weight decay 0,0005, warmup 5 epoch rồi cosine về 0,00001, label smoothing 0,05, AMP FP16, tắt early stopping.
- Batch 32 có 206 batch đầy đủ và một batch 8 ảnh mỗi epoch. Chỉ khi có CUDA OOM, script ghi `seed*_oom.json`, phục hồi đầu epoch và tích lũy gradient hai lần trên 16 ảnh trước khi clip và cập nhật. Batch cuối tính theo đúng 8 ảnh. BatchNorm dùng thống kê của từng nhóm 16 trong chế độ này.
- Bàn giao `mobilevit_s_bs32.zip` hoặc thư mục `handoff/`. Gồm 3 checkpoint tốt nhất, 3 lịch sử, 3 báo cáo từng lớp, `src/models/mobilevit_s.py`, `environment.json` (gồm timm), bảng điểm, trung bình ± độ lệch chuẩn mẫu, phân tích và SHA-256. Giữ các tệp `last.pth` trên Drive để phục hồi.
- Validation riêng. Sáu tập test theo script tổng hợp là NEU sạch, enriched, blur 7 px, blur 11 px, blur gộp và glare. Không lấy trung bình chung sáu tập vì ảnh stress dùng lại cùng ROI.

Từ thư mục giải nén, kiểm tra phiên bản timm trong `environment.json` và nạp từng model như sau.

```python
import torch
from src.models.mobilevit_s import MobileViTS

for seed in (42, 123, 2026):
    ckpt = torch.load(f"mobilevit_s_seed{seed}.pth", map_location="cpu", weights_only=True)
    model = MobileViTS().eval()
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    with torch.inference_mode():
        x = torch.randn(2, 3, 224, 224)
        assert model(x).shape == (2, 6)
        assert model.extract_features(x).shape == (2, 640)
```

## Đối chiếu với lượt batch 16 trước đây

[Xem kết quả cũ](../reports/mobilevit_s/full_80_seed42_v1/). [Tài liệu của phiên bản cũ](https://github.com/lemonsodacute/vision-attention-ml/blob/f9266f3fd729ce0b6aab8f9f4a72b658071fc052/docs/MOBILEVIT_S_COLAB.md) trình bày khác biệt giữa hai nhánh, cách xử lý lỗi scheduler của trainer upstream và lần Windows bị ngắt do lỗi GPU.
