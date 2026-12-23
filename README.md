# onnx-vision-lab

Hands-on lab for edge computer vision on CPU: raw ONNX Runtime YOLO inference (no Ultralytics at runtime), custom multi-object tracking, affine camera-motion compensation, simulated RF-noise tests, dynamic INT8 quantization, CPU latency benchmarks, and small dataset/labeling scripts.

Stack: Python 3.12 · `onnxruntime` · `opencv-python` · `numpy` · `albumentations` · `pytest` · `uv` *(optional export/training: `ultralytics`, `onnx`, CPU PyTorch)*

Built and tested on a Linux laptop with no dedicated GPU (Ryzen 7 7735HS, 32 GB RAM).

![demo](docs/demo_preview.jpg)

## What's in here

- `src/edge_cv/detector.py` - letterbox, BGR->RGB normalize, ONNX Runtime call, OpenCV NMS, stage timings
- `src/edge_cv/fp_filter.py` - optional stage-2 binary crop verifier (`drone` vs `not_drone`) via ONNX Runtime
- `src/edge_cv/reid.py` - fast L2-normalized HSV + spatial crop descriptor & cosine similarity for occlusion Re-ID
- `src/edge_cv/tracker.py` - IoU tracker with dual confidence thresholds (high to start, low to hold), velocity deadzone, occlusion re-acquire (position + optional Re-ID), class-aware matching, skipped-class coasting
- `src/edge_cv/motion.py` - sparse optical flow affine partial 2D camera-motion compensation (`estimateAffinePartial2D`)
- `src/edge_cv/noise.py` - fake RF static (gaussian snow, scanline bands, drop bursts) + optional `median`/`gaussian` denoise
- `src/edge_cv/pipeline.py` - CLI (`edge-cv`) for video/webcam, single model or dual model (`--coco-model`)
- `src/edge_cv/benchmark.py` - CLI (`edge-cv-bench`) for CPU p50/p95 latency, FPS, and RSS
- `scripts/` - onnx export, dynamic INT8 quant, PyTorch vs ORT benchmark, stage-2 PyTorch CNN trainer (`train_fp_filter.py`), frame capture/extract, simple OpenCV bbox labeler, train/val split
- `notebooks/` - Colab/Kaggle notebooks for larger GPU runs (`VisDrone` and unified 3-class `yolo11s`)
- `tests/` - pytest suite for detector, tracker, motion, noise, labels, and HUD

## Run it

```bash
uv sync --python 3.12
.venv/bin/pytest -v
```

Benchmark an ONNX model on CPU:

```bash
.venv/bin/edge-cv-bench --model models/drone_yolo11n_rf_320.onnx --imgsz 320 --threads 4 --runs 60
```

Run drone tracking under simulated RF noise:

```bash
.venv/bin/edge-cv --model models/drone_yolo11n_rf_320.onnx --labels data/drone_v5_rf/data.yaml \
  --source data/quadcopter_sample.webm --imgsz 320 --conf 0.45 --low-conf 0.25 \
  --rf-noise 0.5 --denoise median --threads 4 --show
```

Run 3-class tracking (drone 320 + COCO person/car 640 every 3rd frame):

```bash
.venv/bin/edge-cv --model models/drone_yolo11n_rf_320.onnx --coco-model models/yolo11n_640.onnx \
  --coco-imgsz 640 --coco-every 3 --source data/quadcopter_sample.webm --imgsz 320 \
  --conf 0.45 --low-conf 0.25 --threads 4 --show
```

## Benchmarks (Ryzen 7 7735HS, ORT CPU, 4 threads)

Tested on a 256-frame 1080p quadcopter clip (`quadcopter_sample.webm`, Wikimedia Commons).

RF noise (`--rf-noise 0.5`):

| model | mode | green lock | any track | p50 ms | fps |
|---|---|---:|---:|---:|---:|
| clean yolo11n | clean | 242/256 (94.5%) | 254/256 (99.2%) | 12.41 | 79.4 |
| clean yolo11n | rf 0.5 | 29/256 (11.3%) | 39/256 (15.2%) | 8.87 | 107.4 |
| clean yolo11n | rf 0.5 + median | 84/256 (32.8%) | 119/256 (46.5%) | 9.59 | 98.5 |
| rf-aug yolo11n | clean | 240/256 (93.8%) | 254/256 (99.2%) | 12.67 | 78.1 |
| rf-aug yolo11n | rf 0.5 | 167/256 (65.2%) | 210/256 (82.0%) | 9.76 | 96.8 |
| rf-aug yolo11n | rf 0.5 + median | 218/256 (85.2%) | 249/256 (97.3%) | 10.13 | 93.4 |

3-class resolution / multi-rate trade-off:

| setup | drone | person | car | p50 ms | fps |
|---|---:|---:|---:|---:|---:|
| 320 + 320 (`every=1`) | 310 | 0 | 0 | 29.23 | 32.9 |
| 320 + 640 (`every=1`) | 331 | 158 | 27 | 62.24 | 15.8 |
| 320 + 640 (`every=3`, fixed) | 331 | 84 | 69 | 13.75 | 33.4 |

FP32 vs dynamic INT8 (`QUInt8`):

| model | size | rss | p50 ms | fps | video active lock |
|---|---:|---:|---:|---:|---:|
| fp32 | 10.01 MB | 117.8 MB | 11.33 | 89.0 | 240/256 (93.8%) |
| dynamic int8 | 2.75 MB | 104.9 MB | 17.98 | 55.6 | 213/256 (83.2%) |

PyTorch eager vs ONNX Runtime (`320x320`, 4 threads, same `drone_yolo11n_rf_320` weights):

| runtime | p50 ms | p95 ms | fps | rss |
|---|---:|---:|---:|---:|
| PyTorch eager (`.pt`) | 24.65 | 26.26 | 40.4 | 384.3 MB |
| ONNX Runtime (`.onnx`) | 10.61 | 12.59 | 93.3 | ~117.8 MB* |

*Standalone `edge-cv-bench` process without PyTorch loaded. ORT is **2.32x faster**.

## Notes / what's broken

- The local drone model only trained on ~243 synthetic images (`quailrobot/drone-v5-sample`). It finds the drone well (`250/256` frames at `conf >= 0.25`) but spawns false drone boxes on branches, shadows, and car parts (`119` frames with >1 drone track).
- Training a quick unified 3-class model with `coco128` + 59 negative images dropped those extra drone tracks from `119` to `0`, and overlaps over person/car from `44` to `0` at `86.6 FPS`. Problem: `15` CPU epochs left drone confidence too low (mean `0.17`), and `coco128` only has 46 car boxes.
- Dynamic `QUInt8` made the file 3.64x smaller, but it's slower than FP32 on this AMD CPU (no static QDQ calibration / VNNI).
- Handheld pans in the test video hit `-21.7 px/frame`, which is why the affine CMC and velocity deadzone are in there.

## Todo

- Train a single unified `yolo11s` 640x640 model (`drone`, `person`, `car`) on a GPU with real data and hard negatives (`notebooks/train_unified_3class_colab.ipynb`)
- Try static calibrated INT8 / OpenVINO on CPU, or TensorRT / RKNN on actual edge hardware
- Add appearance Re-ID or a proper Kalman filter if needed after fixing the detector
