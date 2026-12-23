# Training on a Free Kaggle / Colab GPU (VisDrone)

Use this recipe when training on a cloud GPU, then download the exported `.onnx` file into `models/` on your Linux laptop.

## 1. Install
```python
!pip install -q ultralytics onnx
```

## 2. Train a Small Aerial Model
Start with **`yolo11n`** or **`yolo11s`** (nano/small models are realistic for edge CPUs and NPUs).

```python
from ultralytics import YOLO

model = YOLO("yolo11n.pt")
results = model.train(
    data="VisDrone.yaml",   # Ultralytics auto-downloads VisDrone
    epochs=50,
    imgsz=640,
    batch=16,
    device=0,
    # Helpful for noisy aerial video:
    degrees=5.0,
    scale=0.5,
    mosaic=1.0,
    hsv_v=0.4,
)
```

## 3. Export to Static ONNX
```python
best = YOLO("runs/detect/train/weights/best.pt")
best.export(format="onnx", imgsz=640, opset=17, simplify=False, dynamic=False)
```

Download `runs/detect/train/weights/best.onnx` into `~/Desktop/Projects/edge-cv-starter/models/visdrone_yolo11n.onnx`, then benchmark locally:

```bash
uv run edge-cv-bench --model models/visdrone_yolo11n.onnx --imgsz 640 --runs 100
```
