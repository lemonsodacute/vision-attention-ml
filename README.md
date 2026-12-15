# CA-MS-MobileNetV2: Coordinate-Attentive Multi-Scale Steel Micro-Defect Classification

[![CI](https://github.com/codebypython/vision-attention-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/codebypython/vision-attention-ml/actions/workflows/ci.yml)
[![Open Demo in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/codebypython/vision-attention-ml/blob/main/notebooks/02_Demo_Upload_Inspect.ipynb)
[![Open Train in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/codebypython/vision-attention-ml/blob/main/notebooks/01_Train_Pipeline.ipynb)
[![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/codebypython/vision-attention-ml/blob/main/notebooks/01_Train_Pipeline.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3119/)
[![PyTorch 2.6](https://img.shields.io/badge/PyTorch-2.6-ee4c2c.svg)](https://pytorch.org/)

Lightweight convolutional architecture and leakage-free multi-source benchmark for hot-rolled steel surface micro-defect classification under conveyor motion blur and specular glare.

## MobileViT-S V4 · Thử nghiệm đa tỉ lệ và SE

**[Chạy V4 trên Colab](https://colab.research.google.com/github/lemonsodacute/vision-attention-ml/blob/codex/mobilevit-s-ablation/notebooks/05_MobileViT_S_V4.ipynb)** · [Kiến trúc, chi phí và cách dùng bộ nhớ đệm](docs/MOBILEVIT_S_V4.md)

Notebook 05 chỉ huấn luyện V4 rồi đối chiếu theo từng seed với V1. Các bảng đã có trong notebook 04 thuộc V1.

## MobileViT-S results and training

**[View all three seeds in Colab](https://colab.research.google.com/github/lemonsodacute/vision-attention-ml/blob/codex/mobilevit-s-colab/notebooks/04_Results_MobileViT_S.ipynb)** · Saved tables, curves and confusion matrices open without a runtime, GPU or Drive.

[Train or resume MobileViT-S in Colab](https://colab.research.google.com/github/lemonsodacute/vision-attention-ml/blob/codex/mobilevit-s-colab/notebooks/03_Train_MobileViT_S.ipynb)
· [Hướng dẫn chạy, resume và đối chiếu cấu hình](docs/MOBILEVIT_S_COLAB.md)

**Completed benchmark · batch 32 · seeds 42, 123, 2026 · 80 epochs each**

[Download the team ZIP with all three checkpoints](https://github.com/lemonsodacute/vision-attention-ml/releases/download/mobilevit-s-bs32-3seeds-80ep/mobilevit_s_bs32.zip)
· [Results, class errors and plots](reports/mobilevit_s/full_bs32_3seeds_v1/)
· [Mean and sample standard deviation](reports/mobilevit_s/full_bs32_3seeds_v1/summary.csv)
· [Individual weights](https://github.com/lemonsodacute/vision-attention-ml/releases/tag/mobilevit-s-bs32-3seeds-80ep)

Across three independently initialized runs, test Macro-F1 averaged 98.70% on clean NEU,
80.04% on enriched images and 94.81% under glare. Motion blur reduced Macro-F1
to 60.51% at 7 px and 47.19% at 11 px, with 53.97% across both blur levels.

<details>
<summary>Earlier single-seed pilot at batch 16</summary>

**Earlier pilot · batch 16 · seed 42 · 80 epochs.** Validation Macro-F1 selected epoch 65
(96.49%). Test Macro-F1 reached 99.17% on clean NEU, 86.36% on enriched images,
64.17% under motion blur and 98.34% under glare.
[Results, plots and configuration](reports/mobilevit_s/full_80_seed42_v1/)
· [Download the best model](https://github.com/lemonsodacute/vision-attention-ml/releases/download/mobilevit-s-seed42-80ep/best.pth)
· [All checkpoints](https://github.com/lemonsodacute/vision-attention-ml/releases/tag/mobilevit-s-seed42-80ep)

</details>

The current T4 benchmark trains three fresh models with seeds 42, 123 and 2026,
batch size 32, AMP FP16 and 80 epochs each. Run all cells to start or recover.
A new run resolves the branch HEAD and saves its SHA on Drive. Only the saved
SHA is used for recovery. Each seed has a separate directory. Once all three
finish, the notebook evaluates six test splits plus validation and exports
`mobilevit_s_bs32.zip` under `MyDrive/HMUD/mobilevit_s/full_bs32_3seeds_v1/`.
The batch-16 pilot above is excluded from these results.

### Local training

The MobileViT-S experiment uses `timm` with random initialization, six output classes,
224 × 224 `fusion_3ch` inputs, and the upstream locked multi-source split. The current
recipe uses batch 32, seeds 42, 123 and 2026, AdamW, warmup and cosine decay.
Use the T4 notebook for the full run. The local config reads images on demand
to limit host memory. For a CPU-only contract check, run the tests below.
The ROI release contains 1,800 NEU images, 700 Severstal ROIs and 350 X-SDD images.
The class correspondence follows the upstream project's enrichment protocol.

Run these commands from the repository root in PowerShell with Python 3.12.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python.exe -m pip install -r requirements-mobilevit.txt
.\.venv\Scripts\python.exe scripts/prepare_mobilevit_data.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_mobilevit.py -v
.\.venv\Scripts\python.exe -u scripts/run_mobilevit.py
```

Data preparation downloads the upstream ROI release, recreates the training-only
augmentations and stress images, and verifies the locked CSV hashes and split
disjointness. To acquire the original Hugging Face sources again, use
`python -m src.datasets.roi_extractor --build --verify`.

Training writes the best validation Macro-F1 checkpoint, history and evaluation JSON
under `checkpoints/mobilevit_s/`. Evaluation covers validation, clean NEU, enriched,
blur and glare splits. Re-evaluate a saved model with
`python scripts/run_mobilevit.py --evaluate-only checkpoints/mobilevit_s/mobilevit_s_seed42_best.pth`.
The standalone notebooks linked below contain their own architecture definitions.
Use `scripts/run_mobilevit.py` for local runs and the dedicated MobileViT-S notebook for Colab.

- **IEEE Manuscript:** [`reports/IEEE_Paper_CA_MS_MobileNetV2.pdf`](reports/IEEE_Paper_CA_MS_MobileNetV2.pdf) ([Markdown source](reports/IEEE_Paper_CA_MS_MobileNetV2.md))
- **Interactive Publication Viewer:** [`reports/ieee_viewer/index.html`](reports/ieee_viewer/index.html)
- **Full Technical Report (Vietnamese, 6 Chapters):** [`reports/Bao_Cao_Do_An.pdf`](reports/Bao_Cao_Do_An.pdf)
- **Pretrained Checkpoints (22 runs, 80 epochs from scratch):** [GitHub Release v1.0.0](https://github.com/codebypython/vision-attention-ml/releases/tag/v1.0.0)

---

## 1. Key Contributions

1. **Leakage-Free Multi-Source Enrichment (`2,850` source ROIs -> `6,600` training samples):**
   - Balances **NEU-DET** (`1,800` images, 6 classes x 300) with **Severstal Steel** (`700` single-label ROIs across `crazing`, `patches`, `pitted_surface`, `scratches`) and **X-SDD** (`350` images across `inclusion`, `rolled-in_scale`) to reach `475` unique source ROIs per class (`+58.3%`).
   - Enforces a SHA256-locked stratified split (`data/processed/manifests/MANIFEST_LOCK.json`) prior to `cv2.BORDER_REFLECT_101` geometric augmentation, guaranteeing zero cross-split leakage (`0` overlap).
2. **3-Channel Domain Feature Fusion (`fusion_3ch`):**
   - Stacks `[Grayscale | CLAHE (clipLimit=2.0, 8x8) | Bilateral + Sobel Edge]` into a 3-channel input, improving cross-domain `Test_Enriched` Macro-F1 from `26.42%` (raw NEU baseline) to `87.50%` and `Test_Blur` from `54.03%` to `58.44%`.
3. **CA-MS-MobileNetV2 Architecture (`2.612M` params, `0.338G` FLOPs):**
   - Replaces single-scale `3 x 3` depthwise convolutions in intermediate Stages 4-6 (`28 x 28` and `14 x 14`) with channel-split `3 x 3 || 5 x 5` depthwise convolutions and factorized Coordinate Attention (`r=32`).
   - Preserves directional `(H, 1)` and `(1, W)` spatial coordinates for elongated scratches and fine crazing webs while running at `21.86 ms` (`46.0 FPS`) on an NVIDIA RTX 3050 Laptop GPU.
4. **Progressive Conveyor Stress Benchmark:**
   - Evaluates robustness across progressive horizontal motion blur (`0-15 px`) and Gaussian specular glare (`0.00-0.50` amplitude) to break past the `~99%` clean-NEU saturation ceiling.

![CA-MS-MobileNetV2 Architecture Overview](reports/figures/fig01_architecture_overview.png)

---

## 2. Benchmark Results (80-Epoch Scratch Training, Seeds `42, 123, 2026`)

| Model | Params (M) | FLOPs (G) | GPU ms (FPS) | Val F1 (%) | NEU_Clean F1 (%) | Enriched F1 (%) | Blur Combined F1 (%) | Glare F1 (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `MobileNetV2` (Baseline) | 2.232 | 0.326 | 12.40 (81.1) | **97.27 +/- 0.61** | 98.44 +/- 1.50 | 87.50 +/- 2.23 | 58.44 +/- 8.29 | 97.60 +/- 1.27 |
| `CBAM-MobileNetV2` (Reference) | 2.261 | 0.327 | 26.48 (37.8) | 96.00 +/- 0.17 | 98.79 +/- 0.65 | 84.57 +/- 1.38 | **62.16 +/- 10.68** | 95.58 +/- 2.71 |
| **`CA-MS-MobileNetV2` (Proposed)** | 2.612 | 0.338 | 21.86 (46.0) | 96.88 +/- 0.17 | **99.45 +/- 0.28** | **87.75 +/- 2.96** | **62.01 +/- 1.18** | **98.52 +/- 0.70** |

Full CSV/JSON/Markdown tables for all 5 evaluation suites (22 runs total) are available in [`reports/tables/`](reports/tables/).

---

## 3. Quickstart

### 3.0 Run in One Click (Google Colab / Kaggle)

Both standalone notebooks are self-contained and require zero manual setup:
- **Interactive Demo & Stress Inspection:** [Open `02_Demo_Upload_Inspect.ipynb` in Colab](https://colab.research.google.com/github/codebypython/vision-attention-ml/blob/main/notebooks/02_Demo_Upload_Inspect.ipynb) — automatically downloads `checkpoints-v1.0.0.zip` (`~185 MB`) and `sample-images-v1.0.0.zip` (6 representative defect images) from [GitHub Release v1.0.0](https://github.com/codebypython/vision-attention-ml/releases/tag/v1.0.0) when local files are absent, then runs Grad-CAM, Stage-5 CA directional profiles, and conveyor blur/glare stress tests.
- **Full Training Pipeline:** [Open `01_Train_Pipeline.ipynb` in Colab](https://colab.research.google.com/github/codebypython/vision-attention-ml/blob/main/notebooks/01_Train_Pipeline.ipynb) | [Open in Kaggle](https://kaggle.com/kernels/welcome?src=https://github.com/codebypython/vision-attention-ml/blob/main/notebooks/01_Train_Pipeline.ipynb) — automatically downloads `roi224-v1.0.0.zip` (`~75 MB`, balanced `224 x 224` ROIs from NEU-DET, Severstal Steel, and X-SDD + SHA256-locked manifests) on Colab/Kaggle runtimes so you can run full 80-epoch training immediately.

### 3.1 Local Installation

```bash
git clone https://github.com/codebypython/vision-attention-ml.git
cd vision-attention-ml
python -m venv .venv
```

Activate the environment and install dependencies:

- **CUDA 12.4 (GPU training & full benchmark):**
  ```bash
  pip install -r requirements.txt
  ```
- **CPU / macOS / Linux / CI:**
  ```bash
  pip install -r requirements-cpu.txt
  ```

### 3.2 Download Pretrained Checkpoints

Download `checkpoints-v1.0.0.zip` (`~185 MB`, containing all 22 `.pth` weights and `_history.json` logs) from [GitHub Release v1.0.0](https://github.com/codebypython/vision-attention-ml/releases/tag/v1.0.0) and extract it into `checkpoints/`:

```bash
mkdir -p checkpoints
# Place and extract checkpoints-v1.0.0.zip so files live directly under checkpoints/*.pth
```

### 3.3 Run Contract & Publication Tests

```bash
python -u -m unittest tests/test_wave1_contracts.py tests/test_wave1_ieee_upgrade.py tests/test_wave5_publications.py -v
```

### 3.4 Dataset Preparation & Reproduction

1. Download raw datasets (**NEU-DET**, **Severstal Steel Defect Detection**, **X-SDD**) into `data/raw/{neu_det,severstal,xsdd}/` (see [`docs/01_TECHNICAL_DESIGN_AND_CONTRACT.md`](docs/01_TECHNICAL_DESIGN_AND_CONTRACT.md) for directory layout).
2. Extract balanced `224 x 224` ROIs and verify the SHA256-locked manifests in `data/processed/manifests/`:
   ```bash
   python -m src.datasets.roi_extractor --verify
   ```
3. Train all 22 models (`run_batch1.py`, `run_batch2.py`) or regenerate all tables and 12 IEEE figures (`600 DPI` PNG + vector PDF):
   ```bash
   python -u scripts/generate_all_results.py
   ```
4. Launch the interactive publication viewer locally:
   ```bash
   python -m http.server 8765 --directory reports
   # Open http://127.0.0.1:8765/ieee_viewer/index.html
   ```

---

## 4. Repository Structure

```text
vision-attention-ml/
├── configs/default.yaml              # Unified training, augmentation, and model hyperparameters
├── data/processed/manifests/         # SHA256-locked train/val/test CSVs + MANIFEST_LOCK.json
├── src/
│   ├── datasets/                     # ROI extraction, 3-ch fusion transforms, PyTorch Dataset
│   ├── models/                       # MobileNetV2, CBAM-MobileNetV2, CoordinateAttention, CA-MS-MobileNetV2
│   ├── engine/                       # Training loop, contiguous memory optimization, stress generator
│   └── evaluation/                   # Metrics, Grad-CAM, CA directional profiles, IEEE plotting
├── scripts/                          # Batch training, result aggregation, PDF paper/report builders
├── notebooks/                        # Standalone Kaggle/Colab training & Grad-CAM demo notebooks
├── reports/
│   ├── IEEE_Paper_CA_MS_MobileNetV2.pdf
│   ├── Bao_Cao_Do_An.pdf             # 6-chapter technical report (Vietnamese)
│   ├── figures/                      # 12 figures (600 DPI PNG + vector PDF)
│   ├── tables/                       # Tables 1-5 (.csv, .json, .md) + all_checkpoints_eval.json
│   └── ieee_viewer/                  # Interactive HTML figure/table/paper viewer
├── tests/                            # Contract, Gate, Checkpoint, Notebook, and Publication tests
├── DESIGN.md / tokens.json           # Visual design tokens for the interactive viewer
├── CITATION.cff                      # Citation metadata
└── LICENSE                           # MIT License
```

---

## 5. Citation & License

This project is released under the [MIT License](LICENSE). If you use this codebase, manifests, or pretrained weights in your research, please cite:

```bibtex
@software{ca_ms_mobilenetv2_2026,
  title  = {CA-MS-MobileNetV2: Coordinate-Attentive Multi-Scale Lightweight Convolutional Network for Hot-Rolled Steel Micro-Defect Classification Under Conveyor Motion Blur and Specular Glare},
  author = {{Machine Learning and Applications Research Group}},
  year   = {2026},
  url    = {https://github.com/codebypython/vision-attention-ml},
  version = {1.0.0}
}
```
