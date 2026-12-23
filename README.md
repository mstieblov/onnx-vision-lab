# edge-cv-starter

A Track A (**Computer Vision & Edge AI**) project built for a **CPU-only Linux laptop** (AMD Ryzen 7 7735HS / 32 GB RAM) with optional **Kaggle / Colab GPU training**.

![Side-by-side demo: 3-class affine CMC tracking and RF-noise resilience](docs/demo_preview.jpg)

## Key Features

- **Raw ONNX Runtime Detector** (`src/edge_cv/detector.py`) — letterbox resize, BGR→RGB normalization, OpenCV NMS, and per-stage latency timings (`prep | infer | nms | track`), with zero Ultralytics runtime overhead.
- **Two-Threshold Hysteresis Tracker** (`src/edge_cv/tracker.py`) — ByteTrack-style dual thresholds (`--conf` to spawn, `--low-conf` to keep confirmed green locks alive under noise), `min_hits` glitch suppression, velocity coasting (`--lost-buffer`), and class-aware matching.
- **3-Class Tracking Mode** (`--coco-model`) — merges custom **`drone`** (`green`) with COCO **`person`** (`cyan`) and **`car`** (`yellow`), with independent `--coco-imgsz` and `--coco-every` controls.
- **RF-Noise Simulator & Denoising** (`src/edge_cv/noise.py`) — reproducible Gaussian snow, scanline glitches, and signal-drop bursts (`--rf-noise 0.0..1.0`) plus fast `--denoise median|gaussian`.
- **Dataset & Edge Tooling** (`scripts/`):
  - `export_onnx.py` — export `.pt` → static `.onnx`
  - `quantize_onnx.py` — dynamic INT8 quantization (`QUInt8`)
  - `capture_frames.py` / `extract_frames.py` / `label_frames.py` / `split_dataset.py` — local dataset workflow
- **Unit Tests** (`tests/`) — `pytest` suite covering preprocessing/NMS, hysteresis tracking, class isolation, RF noise, label loading, and HUD rendering.

## Quickstart

```bash
cd ~/Desktop/Projects/edge-cv-starter
uv sync --python 3.12

# Run unit tests
.venv/bin/pytest -v

# Benchmark ONNX latency, FPS, and RAM
.venv/bin/edge-cv-bench --model models/drone_yolo11n_rf_320.onnx --imgsz 320 --threads 4 --runs 60

# Single-class drone tracking under simulated RF noise + median denoise
.venv/bin/edge-cv --model models/drone_yolo11n_rf_320.onnx --labels data/drone_v5_rf/data.yaml \
  --source data/quadcopter_sample.webm --imgsz 320 --conf 0.45 --low-conf 0.25 \
  --rf-noise 0.5 --denoise median --threads 4 --show

# 3-class tracking (drone 320 + person/car 640)
.venv/bin/edge-cv --model models/drone_yolo11n_rf_320.onnx --coco-model models/yolo11n_640.onnx \
  --coco-imgsz 640 --source data/quadcopter_sample.webm --imgsz 320 \
  --conf 0.45 --low-conf 0.25 --threads 4 --show
```

## Measured Benchmarks (AMD Ryzen 7 7735HS, ONNX Runtime CPU, 4 threads)

### 1. RF-Noise Robustness (`quadcopter_sample.webm`, 256 frames)

| Model | Condition | Green Lock | Any Track | Latency p50 | Mean FPS |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Clean-trained `yolo11n` | Clean | 242 / 256 (94.5%) | 254 / 256 (99.2%) | 12.41 ms | 79.4 |
| Clean-trained `yolo11n` | RF noise `0.5` | 29 / 256 (11.3%) | 39 / 256 (15.2%) | 8.87 ms | 107.4 |
| Clean-trained `yolo11n` | RF noise `0.5` + `median` | 84 / 256 (32.8%) | 119 / 256 (46.5%) | 9.59 ms | 98.5 |
| **RF-augmented `yolo11n`** | Clean | 240 / 256 (93.8%) | 254 / 256 (99.2%) | 12.67 ms | 78.1 |
| **RF-augmented `yolo11n`** | RF noise `0.5` | **167 / 256 (65.2%)** | **210 / 256 (82.0%)** | 9.76 ms | 96.8 |
| **RF-augmented `yolo11n`** | RF noise `0.5` + `median` | **218 / 256 (85.2%)** | **249 / 256 (97.3%)** | **10.13 ms** | **93.4** |

### 2. Small-Object Resolution Trade-Off (3-Class Mode)

| Setup | `drone` Hits | `person` Hits | `car` Hits | Latency p50 | Mean FPS |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `320` + `320` | 310 | 0 | 0 | 29.23 ms | 32.9 |
| `320` + `640` | 331 | 158 | 27 | 62.24 ms | 15.8 |

### 3. Dynamic INT8 Quantization (Why You Always Benchmark!)

| Model | Size | Peak RSS | Pure Infer p50 | Pure FPS | Video Active Lock |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `drone_yolo11n_rf_320.onnx` (FP32) | 10.01 MB | 117.8 MB | **11.33 ms** | **89.0** | **240 / 256 (93.8%)** |
| `drone_yolo11n_rf_320_int8.onnx` (QUInt8) | **2.75 MB** | **104.9 MB** | 17.98 ms | 55.6 | 213 / 256 (83.2%) |

Dynamic `QUInt8` shrinks the model **3.64×** and saves RAM, but on x86 AMD CPU without static calibrated QDQ/VNNI it is slower than FP32—FP32 remains the best choice on this laptop, while static INT8 shines on NPU/Jetson edge boards.

## Limitations & Engineering Lessons
- **Small synthetic drone data:** Training on 243 synthetic drone renders (`drone_yolo11n_rf_320.onnx`) gives high recall (`250/256` frames at `conf >= 0.25`) but spawns false positives on dark clutter/branches (`119` frames with `>1 drone` track, `38–44` overlapping `person`/`car`).
- **Hard negatives wipe out ghosts, at a recall cost:** Adding 59 real-world negative images + 108 COCO images (`unified_3class_320.onnx`) dropped `>1 drone` ghost tracks from **`119 → 0`** and overlaps from **`44 → 0`** at **86.6 FPS**, but 15 CPU epochs left the model too timid (`mean conf 0.17`) and `coco128` only had 46 car boxes.
- **Dynamic INT8 isn't always faster:** Dynamic `QUInt8` shrank the model **3.64×** (`10.01 MB → 2.75 MB`), but on x86 AMD CPU without calibrated static QDQ/VNNI it ran slower than FP32 (**17.98 ms vs 11.33 ms**).
- **Camera motion matters:** Handheld pans in `quadcopter_sample.webm` reached **-21.7 px/frame**; adding RANSAC affine 2D CMC (`src/edge_cv/motion.py`) + velocity deadzone stopped stationary targets drifting on camera pans.
- **Tracker ≠ detector:** Occlusion recovery and hysteresis smooth dropouts, but true stability on moving cameras requires a larger real-world dataset trained into **one unified 3-class model**.

## Cloud Training (Kaggle / Google Colab)
For larger real-world aerial datasets:
- **VisDrone aerial detection:** `notebooks/train_visdrone_colab.ipynb`
- **Unified 3-class (`drone`, `person`, `car`) `yolo11s` at `640×640`:** `notebooks/train_unified_3class_colab.ipynb`

Upload to a free T4/P100 GPU, export `best.onnx`, and drop it into `models/`.
