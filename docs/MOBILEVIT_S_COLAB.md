# MobileViT-S: hướng dẫn fork và train bằng Google Colab

Nhánh `mobilevit-s` thêm MobileViT-S vào pipeline phân loại lỗi thép của Kiên.
Code gốc: https://github.com/codebypython/vision-attention-ml.
Bản fork: https://github.com/lemonsodacute/vision-attention-ml.

## 1. Fork, clone và branch là gì?

**Fork** tạo một repository trong tài khoản GitHub của bạn, có liên hệ với repository gốc.
Bạn có thể sửa code và lưu các thí nghiệm vào bản fork của mình. Thay đổi này không tự cập nhật repository của Kiên.

**Clone** tải repository và lịch sử Git xuống một máy để chỉnh sửa hoặc chạy code.
Máy đó có thể là máy Windows của bạn hoặc máy chủ Google Colab.

**Branch** là một nhánh làm việc trong repository. Nhánh `mobilevit-s` chứa phần bổ sung cho model của bạn.
`origin` thường chỉ bản fork của bạn; `upstream` thường chỉ repository gốc của Kiên.

Nếu nhóm cần nhập code của bạn về repository gốc, bạn mở một **pull request** để Kiên xem và quyết định hợp nhất.
Chỉ chạy train trên fork thì chưa cần pull request.

Tài liệu GitHub: https://docs.github.com/en/pull-requests/how-tos/work-with-forks/fork-a-repo.

## 2. Máy 8 GB RAM nên chạy ở đâu?

Đề xuất bắt đầu với **Google Colab có GPU**. Máy cá nhân mở trình duyệt; dữ liệu, RAM phục vụ train và GPU nằm trên runtime Colab.
RAM máy cá nhân và bộ nhớ GPU là hai yếu tố khác nhau: chỉ biết máy có 8 GB RAM chưa đủ để đánh giá tốc độ train cục bộ.

Colab có lựa chọn miễn phí nhưng GPU và thời lượng phiên không được bảo đảm.
Bắt đầu từ bản miễn phí; kiểm tra GPU trong notebook trước khi chạy.
Không cần mua gói trả phí để làm bước kiểm tra ban đầu.

Nguồn: https://research.google.com/colaboratory/faq.html.

Mở notebook:

https://colab.research.google.com/github/lemonsodacute/vision-attention-ml/blob/mobilevit-s/notebooks/03_Train_MobileViT_S.ipynb

Trong Colab, chọn **Runtime → Change runtime type → GPU** (chọn T4 nếu có).
Sau đó chạy lần lượt các ô từ trên xuống. Nếu dùng giao diện tiếng Việt, mục tương ứng là thay đổi loại môi trường chạy.

## 3. Thí nghiệm này dùng dữ liệu nào?

Đây là **benchmark sáu lớp do repository xây dựng từ ba nguồn**, không phải ba bài toán train độc lập trên toàn bộ dataset gốc.

| Nguồn | Cách repository sử dụng |
|---|---|
| `newguyme/neu_cls` | 1.800 ảnh thuộc sáu lớp NEU. |
| `Voxel51/severstal_steel_defects` | 700 vùng lỗi được chọn từ ảnh một nhãn và ánh xạ sang bốn lớp của benchmark. |
| `Zhaosxian/SteelDefectX` | 350 ảnh thuộc các loại inclusion/oxide scale được chọn và ánh xạ sang hai lớp của benchmark. |

Sáu lớp đầu ra theo thứ tự của repo:

`crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, `scratches`.

Ảnh được chia theo manifest trước khi tăng cường:

| Tập | Số ảnh/mẫu |
|---|---:|
| Train gốc | 1.938 |
| Train sau tăng cường | 6.600 |
| Validation | 342 |
| Test NEU sạch | 360 |
| Test nguồn bổ sung | 210 |

Các bản blur/glare được tạo từ tập test theo cùng công thức của repo.
Không dùng test để chọn checkpoint hoặc điều chỉnh siêu tham số. Checkpoint tốt nhất được chọn bằng Macro-F1 trên validation; nếu gần bằng nhau thì dùng validation loss.

### Phân biệt tên dataset trong báo cáo

Link ghi “X-SDD” trong yêu cầu thực tế trỏ tới **SteelDefectX**, một bộ tổng hợp có sử dụng NEU, GC10, X-SDD và S3D.
Repository hiện đặt tên nguồn này là `xsdd` và lọc một phần dữ liệu từ đó.
Khi báo cáo, ghi rõ nguồn tải và cách chọn/ánh xạ theo benchmark của repo; không gọi thí nghiệm này là kết quả trên toàn bộ X-SDD gốc.
Nguồn tác giả: https://github.com/Zhaosxian/SteelDefectX.

Severstal nguyên bản có thể có nhiều loại lỗi trong một ảnh; pipeline này đã chọn ROI một nhãn nên vẫn dùng `CrossEntropyLoss` cho sáu lớp.
Không thay trực tiếp dữ liệu gốc vào loader hiện tại hoặc đổi loss sang multi-label nếu vẫn muốn so sánh cùng benchmark.

## 4. Cấu hình MobileViT-S

| Thành phần | Thiết lập |
|---|---|
| Kiến trúc | `timm` MobileViT-S, giữ nguyên width/depth |
| Khởi tạo | Từ đầu: `pretrained=False` |
| Ảnh đầu vào | 224 × 224, giữ theo pipeline repo |
| Ba kênh | Grayscale, CLAHE, Bilateral + Sobel (`fusion_3ch`) |
| Chuẩn hóa | Mean/std tính từ train |
| Số lớp | 6 |
| Epoch chính thức | 80 |
| Batch size | 32 |
| Optimizer | AdamW, learning rate 0.001, weight decay 0.0005 |
| Lịch learning rate | Warmup 5 epoch, sau đó cosine |
| Loss | CrossEntropyLoss, label smoothing 0.05 |
| Seed ban đầu | 42 |
| Báo cáo nhiều lần chạy | 42, 123, 2026 |

MobileViT-S pretrained ImageNet thường dùng ảnh 256 × 256. Thí nghiệm này chủ động giữ 224 × 224 và train từ đầu để dùng chung dữ liệu, tiền xử lý và recipe của nhóm.
Đây không phải fine-tune checkpoint pretrained. Không tự thêm chuẩn hóa ImageNet vào ba kênh fusion.
Nguồn kiến trúc: https://huggingface.co/timm/mobilevit_s.cvnets_in1k.

Wrapper cung cấp `forward`, `extract_features` và tầng `conv_head` để tương thích với trainer, evaluation và Grad-CAM.
Embedding MobileViT-S có 640 chiều; không ép thành 1.280 chiều của MobileNetV2.

## 5. Quy trình chạy

Notebook tự clone nhánh, cài dependencies cần thiết và gọi bộ chuẩn bị dữ liệu.
Code được lấy từ fork của bạn; dữ liệu chuẩn được tải từ release `v1.0.0` của repo Kiên.

### Chuẩn bị dữ liệu

```bash
python -m pip install -r requirements-mobilevit.txt
python scripts/prepare_mobilevit_data.py
```

Bộ chuẩn bị kiểm tra SHA256 của gói tải, khôi phục các CSV đúng bản phát hành và tạo các ảnh augmentation/stress còn thiếu từ dữ liệu gốc.
Nó giữ nguyên cách chia tập và khóa manifest. Nếu thiếu dữ liệu thật hoặc kiểm tra thất bại, chương trình báo lỗi để xử lý.

### Chạy thử hai epoch

```bash
python scripts/train_mobilevit_s.py --epochs 2 --seeds 42 --save-dir runs/mobilevit_smoke --skip-eval
```

Lần chạy này kiểm tra dữ liệu thật, GPU, training loop và checkpoint. Kết quả hai epoch không phải kết quả benchmark cuối cùng.
Trong Colab, notebook lưu đầu ra vào Google Drive để tránh mất khi runtime bị xóa.

### Chạy chính thức

Trong ô chạy chính thức của notebook, đổi `RUN_FULL_TRAINING = False` thành `True`, giữ `SEEDS = [42]`, `BATCH_SIZE = 32` và `TOTAL_EPOCHS = 80`, rồi chạy ô đó.
Để tiếp tục lần chạy bị ngắt, bật thêm `RESUME_FULL_TRAINING = True`.

```bash
python scripts/train_mobilevit_s.py --epochs 80 --seeds 42 --save-dir runs/mobilevit_main
```

Sau khi chạy ổn một seed, có thể chạy đủ ba seed theo recipe của nhóm:

```bash
python scripts/train_mobilevit_s.py --epochs 80 --seeds 42 123 2026 --save-dir runs/mobilevit_three_seeds
```

Các seed thay đổi khởi tạo model và thứ tự lấy batch; danh sách ảnh trong train/validation/test vẫn giữ nguyên.
Lần chạy hoàn tất tự đánh giá checkpoint tốt nhất trên các tập evaluation và lưu thống kê.

### Chạy tiếp sau khi ngắt

Kết nối lại GPU, chạy lại các ô thiết lập và chuẩn bị dữ liệu, dùng đúng thư mục output cũ rồi thêm `--resume`:

```bash
python scripts/train_mobilevit_s.py --epochs 80 --seeds 42 --save-dir runs/mobilevit_main --resume
```

Giữ nguyên số epoch mục tiêu, batch size, seed, siêu tham số và dữ liệu.
Checkpoint `last` chứa trạng thái sau một epoch hoàn tất: model, optimizer, scheduler, mixed precision scaler, RNG, lịch sử và best checkpoint.
Nếu ngắt giữa epoch, phần epoch đang dở phải chạy lại. Việc chuyển GPU hoặc phiên bản thư viện có thể làm kết quả số thay đổi.

Không dùng checkpoint của lần thử 2 epoch để tiếp tục thành một thí nghiệm 80 epoch: lịch learning rate khác nhau.
Giữ hai thư mục riêng. Nếu bị hết bộ nhớ GPU, chọn batch nhỏ hơn cho **một lần chạy mới**, ghi rõ thay đổi và thống nhất lại với nhóm trước khi so sánh.

## 6. Đầu ra cần giữ

- `*_best.pth`: weights tốt nhất theo validation, dùng đánh giá/suy luận.
- `*_last.pth`: trạng thái để chạy tiếp sau khi ngắt.
- `*_history.json`: loss, accuracy, validation Macro-F1 và learning rate theo epoch.
- `*_run_*.json`: cấu hình, phiên bản thư viện, phần cứng và commit của code.
- `*_evaluation.json`: kết quả từng tập evaluation.
- `*_evaluation_arrays.npz`: nhãn, dự đoán, logits và embeddings.
- `mobilevit_s_seeds_*_summary.json`: tổng hợp các seed được chạy cùng lệnh.

Trainer báo validation Macro-F1 dưới dạng phần trăm trong console; trong history, giá trị F1 nằm trong 0–1.
File evaluation theo convention của repo dùng accuracy/F1 theo thang 0–100.

Latency phụ thuộc GPU/CPU và cách đo. Chỉ so tốc độ khi dùng cùng phần cứng và cùng thiết lập đo.
Ước lượng FLOPs/MACs hiện tại của repo dùng THOP; các phép attention có thể chưa được đếm đầy đủ, nên không coi đó là số FLOPs chính xác tuyệt đối cho MobileViT.

## 7. Lưu ý khi so sánh với kết quả cũ của nhóm

Nhánh này sửa kiểm tra optimizer step trong `src/engine/trainer.py`: bỏ phụ thuộc vào private attribute `_step_count` để lịch warmup/cosine thực sự tiến sau epoch có cập nhật trọng số.
Cách kiểm tra mới tương ứng với cách notebook standalone gốc của Kiên đã dùng.

Vì vậy, cần biết các baseline cũ được train bằng notebook hay source trainer và xem learning-rate history trước khi so sánh trực tiếp với bảng kết quả đã xuất bản.
Cách chắc chắn nhất là chạy các baseline và MobileViT-S bằng cùng phiên bản trainer và cấu hình được ghi lại.
Nhánh này không tự chạy lại toàn bộ các baseline hoặc tạo số accuracy cho thí nghiệm chưa hoàn tất.

## 8. Tải code về Windows nếu muốn đọc/sửa

Không bắt buộc cài môi trường train trên máy Windows để dùng notebook Colab.
Nếu đã cài Git, mở PowerShell ở thư mục muốn chứa project:

```powershell
git clone --branch mobilevit-s https://github.com/lemonsodacute/vision-attention-ml.git
cd vision-attention-ml
git remote add upstream https://github.com/codebypython/vision-attention-ml.git
git remote -v
```

Sau khi sửa code, kiểm tra `git status`, chọn các file code/config cần commit rồi push nhánh `mobilevit-s` vào `origin`.
Dữ liệu, checkpoint và kết quả train lớn nên giữ ở nơi lưu trữ riêng; không đưa chúng vào commit code.

Notebook `01_Train_Pipeline.ipynb` gốc là standalone và tự định nghĩa các model MobileNet. Để dùng phần mở rộng này, mở **`03_Train_MobileViT_S.ipynb`**.

## 9. Kiểm tra trước khi bàn giao

Môi trường kiểm tra: Python 3.12.16, PyTorch 2.6.0 CPU, torchvision 0.21.0 CPU, timm 1.0.32, OpenCV 5.1.0.

- Hai test mới trong `tests/test_mobilevit_s.py` đạt: forward/backward, embedding, Grad-CAM, checkpoint reload và tiếp tục train sau gián đoạn khớp lần chạy liền mạch trên CPU.
- Bộ chuẩn bị dữ liệu chạy hai lần đạt, kiểm tra 11 CSV theo khóa, 11.239 đường dẫn ảnh và không có `origin_id` trùng giữa train/validation/test theo bộ kiểm tra của repo.
- Chạy tích hợp MobileViT-S một epoch trên một phần dữ liệu thật (12 train, 6 validation, 6 test): lưu/nạp checkpoint và xuất evaluation JSON/NPZ đạt. Đây là kiểm tra phần mềm, không phải kết quả accuracy để báo cáo.
- Sáu test contract gốc đạt. Hai test gốc yêu cầu CUDA/GPU latency không đạt trong môi trường CPU; không sửa các test đó để bỏ điều kiện phần cứng.
- Notebook đã kiểm tra cấu trúc JSON và cú pháp các ô code. Chưa chạy notebook trên runtime Colab/Google Drive thật, chưa chạy 80 epoch và chưa xác minh tốc độ hoặc bộ nhớ GPU.

Chạy lại các test mới:

```bash
python -m unittest tests.test_mobilevit_s -v
```
