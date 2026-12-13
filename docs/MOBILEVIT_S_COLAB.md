# MobileViT-S trên Google Colab

[Mở notebook](https://colab.research.google.com/github/lemonsodacute/vision-attention-ml/blob/codex/mobilevit-s-colab/notebooks/03_Train_MobileViT_S.ipynb) · [Xem code train cố định](https://github.com/lemonsodacute/vision-attention-ml/tree/affba9708b71186189ecb68cd4c676d14f3a2d12)

## Bắt đầu

1. Đăng nhập Colab. Chọn **Runtime → Change runtime type → GPU → Save**. Chạy bước 1 để kiểm tra CUDA và nhân ma trận.
2. Chạy bước 2–3. Notebook tải commit `affba97` từ fork, giữ cặp PyTorch và torchvision có sẵn, cài timm 1.0.32 như lần Windows. Dùng Python ≥ 3.11 và PyTorch ≥ 2.6.
3. Chạy bước 4, kết nối Drive, giữ `RUN_NAME = "full_80_seed42_v1"`. Chỉ mở một phiên ghi vào thư mục đó.
4. Chạy bước 5–6 để tải [ROI v1.0.0 của Kiên](https://github.com/codebypython/vision-attention-ml/releases/tag/v1.0.0) xuống ổ tạm và kiểm tra. Nếu không tải được, chép ZIP gốc `roi224-v1.0.0.zip` vào `MyDrive/HMUD/mobilevit_s/` rồi chạy lại. Khi sai hash, kiểm tra đúng bản ZIP và checkout. Tránh chạy `--build` vì lệnh đó dựng lại dữ liệu gốc.
5. Chạy bước 7 trên ảnh thật. Script chạy hai epoch ngắn, mỗi epoch hai batch train và hai batch validation. Nó lưu sau epoch 1 và nạp lại trước epoch 2. Chờ **PASS**. Không so sánh các điểm số thử với kết quả chính.
6. Đổi `ACTION` từ `skip` sang `start` ở bước 8. Thư mục đích phải trống. Lượt chính bắt đầu từ epoch 1, tính trên toàn bộ 6.600 ảnh train và 342 ảnh validation.
7. Chờ thông báo lưu 80/80 rồi chạy bước 9. Script dùng model tốt nhất theo validation để chấm điểm. Nếu phiên bị ngắt khi đánh giá, chạy lại 1–6 rồi chọn `EVALUATE_ONLY=True` ở bước 9.

## Tiếp tục khi bị ngắt

Chạy lại 1–6 trên GPU, kết nối đúng Drive, giữ nguyên `RUN_NAME` và chọn `ACTION="resume"` ở bước 8. Bước 7 có thể bỏ qua. Ví dụ, `last.pth` ghi epoch 27 thì bước tối ưu tiếp theo thuộc epoch 28. Các batch chưa lưu của một epoch chạy dở sẽ chạy lại. Nếu chưa lưu được epoch đầu tiên, dùng thư mục mới và `start`.

Mỗi lần ghi dùng tệp tạm cùng thư mục, flush, fsync và thay thế. `last.pth` được ghi trước, có cả model tốt nhất. Khi resume, trainer khôi phục các tệp phụ từ đó nếu lần xuất trước bị ngắt. Hãy kiểm tra Drive đã đồng bộ trước khi xóa runtime. Không phiên bản phần mềm nào có thể bảo đảm đồng bộ khi dịch vụ Drive ngắt giữa lần ghi.

Nếu cấu hình khác, xem các cặp giá trị đã lưu và hiện tại trong lỗi. Kiểm tra commit, phiên bản torch, timm, OpenCV, manifest và kiểu lượt chạy. Khi thay GPU, kết quả số có thể khác. Trainer kiểm tra tính tương thích của trạng thái CUDA, scaler và chuẩn hóa trước khi tiếp tục. Không sửa metadata hoặc dùng checkpoint thử để vượt kiểm tra.

Trên Colab, kênh Sobel có thể làm mean và std lệch cỡ 10⁻⁹ khi tính lại. Trainer kiểm tra với sai số tuyệt đối tối đa bằng epsilon float32 (khoảng 1,19 × 10⁻⁷) rồi dùng đúng mean và std đã lưu cho mọi tập. Sai khác lớn hơn sẽ dừng resume.

## Điều kiện so sánh

- Nhánh gốc của lần Windows là `codex/mobilevit-s` tại `b8260b3`. Log có 43/80 epoch rồi bị ngắt do **GPU is lost**. Cấu hình tắt early stopping. Checkpoint duy nhất ghi `best_epoch=16`, `val_macro_f1=0.9618949962584066`, seed 42 và trọng số `backbone.*`. Nó thiếu optimizer, scheduler, scaler, RNG, lịch sử và cấu hình train đầy đủ. Chỉ dùng để đánh giá. Lần mới khởi tạo ngẫu nhiên.
- Đối chiếu nhánh `mobilevit-s` tại `2e2a07a`. Dùng lại cách kiểm hash ZIP, xử lý LF/CRLF, lưu nguyên tử, đóng gói best và lưu RNG. Nhánh đó dùng batch 32, tên trọng số `model.*` và không chuyển tùy chọn đọc ảnh theo nhu cầu vào loader. Giữ adapter `backbone.*` và batch 16 của lần Windows. Schema mới chỉ nhận `last.pth` do quy trình này tạo.
- MobileViT-S với `pretrained=False`, dropout 0,2, sáu lớp và ảnh 224 × 224. Chiếu ảnh xám thành ba kênh gồm ảnh gốc, CLAHE và độ lớn Sobel sau lọc bilateral. Tính mean/std trên riêng `train_aug.csv`. Đọc ảnh theo nhu cầu, `cache_in_ram=false`, `num_workers=0`. Việc tắt cache sau lần Windows đã được kiểm tra cho cùng mean/std trên dữ liệu thật.
- ROI gộp gồm 1.800 NEU, 700 Severstal, 350 X-SDD. Dùng đúng ánh xạ nhãn của Kiên. Có 1.938 ảnh gốc train, 6.600 ảnh sau augmentation, 342 validation, 360 NEU sạch và 210 enriched. Blur 720 và glare 360 bắt nguồn từ NEU sạch. Không chia lại tập. Không dùng điểm test để chọn model hoặc tinh chỉnh.
- AdamW, LR gốc 0,001, weight decay 0,0005, CrossEntropyLoss với label smoothing 0,05, clip norm 2 và AMP FP16 với scale ban đầu 1024. Cả hai nhánh MobileViT dùng `LambdaLR` với warmup 5 epoch rồi cosine hướng tới 0,00001. Nhánh tham khảo ghi `CosineAnnealingLR` trong YAML nhưng mã thực dùng `LambdaLR`. LR của epoch 1–6 lần lượt là 0,0002, 0,0004, 0,0006, 0,0008, 0,001 và 0,001.
- Trainer upstream `d3e8fa5` dựa vào `optimizer._step_count`. AdamW trên PyTorch 2.6 của máy thử thiếu trường này nên scheduler có thể bị giữ ở LR đầu. Nhánh Windows đã dùng thay đổi scale của GradScaler để nhận biết bước cập nhật hợp lệ. Giữ cơ chế đó, gọi scheduler sau epoch có cập nhật, lưu trạng thái sau khi bước LR. Đã đối chiếu khớp 43/43 giá trị LR ở độ chính xác của log. Khi so sánh 4 model, nên đối chiếu thêm log LR của các thành viên dùng trainer upstream.
- Chọn best theo Macro-F1 validation. Khi chênh lệch không quá 0,00001, ưu tiên validation loss thấp hơn. Dùng cùng seed 42 cho lần này. Một seed chỉ cho một lần đo.

## Tệp bàn giao

| Tệp mã nguồn | Vai trò |
|---|---|
| `notebooks/03_Train_MobileViT_S.ipynb` | Các bước chạy, kiểm tra Drive, GPU và hiển thị biểu đồ |
| `configs/mobilevit_s.yaml` | Ghi rõ khởi tạo từ đầu |
| `requirements-mobilevit-colab.txt` | Phụ thuộc Colab, giữ PyTorch CUDA của runtime |
| `scripts/prepare_mobilevit_data.py` | Tái sử dụng script cũ, kiểm SHA-256 và khôi phục byte CSV đúng bản phát hành |
| `src/datasets/roi_extractor.py` | Chỉ nạp thư viện datasets khi cần tải lại NEU từ nguồn thô |
| `src/engine/epoch_checkpoint.py` | Ghi tệp tạm, xác thực checkpoint và khôi phục RNG |
| `src/engine/trainer.py` | Lưu mỗi epoch và resume theo chế độ tùy chọn, giữ hành vi mặc định cho model khác |
| `scripts/mobilevit_colab.py` | Kiểm soát cấu hình, tách thử và chính, đánh giá và xuất báo cáo |
| `tests/test_mobilevit_colab.py` | So sánh với chạy liên tục, giả lập lỗi ghi, từ chối checkpoint sai và đánh giá sớm |
| `README.md` và tài liệu này | Hướng dẫn và đối chiếu hai nhánh |

Kết quả nằm dưới `MyDrive/HMUD/mobilevit_s/`. Lượt thử dùng `smoke/<thời điểm UTC>/`. Lượt chính mặc định dùng `full_80_seed42_v1/`.

| Đầu ra chính | Nội dung |
|---|---|
| `last.pth` | Model cuối epoch, AdamW, scheduler, AMP scaler, epoch, lịch sử, cấu hình, bản best, RNG Python/NumPy/Torch CPU/CUDA và bộ sinh hoán vị train |
| `best.pth` | Model tốt nhất theo validation, danh sách lớp, mean và std. Chỉ cập nhật khi cải thiện hoặc phục hồi tệp |
| `config.json`, `history.json` | Cấu hình, commit, hash khóa dữ liệu, loss, accuracy, Macro-F1 và LR. Accuracy và F1 trong lịch sử dùng thang 0–1 |
| `run.json` | Thông tin phần cứng và kết quả kiểm tra dữ liệu sau khi chạy xong |
| `evaluation.json`, `metrics.csv` | Điểm theo tập trên thang phần trăm. JSON thêm chỉ số theo lớp, ma trận nhầm lẫn, kích thước và tốc độ trên phần cứng đang dùng |
| `curves.png`, `confusion_clean.png`, `confusion_stress.png` | Loss, validation Macro-F1 và ma trận nhầm lẫn đã chuẩn hóa theo hàng |

Các tệp Windows cũ vẫn ở `checkpoints/mobilevit_s/` trên máy. Không cần tải chúng lên Colab.
