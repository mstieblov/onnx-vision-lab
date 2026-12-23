"""Standard 80-class COCO label names used by pretrained YOLO11 checkpoints."""

COCO_CLASSES: tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
)


def class_name(class_id: int, labels: tuple[str, ...] = COCO_CLASSES) -> str:
    """Return human-readable class name, falling back to ``c=<id>``."""
    if 0 <= class_id < len(labels):
        return labels[class_id]
    return f"c={class_id}"


def load_labels(path: str | None) -> tuple[str, ...]:
    """Load class names from a YOLO data.yaml or plain newline-delimited .txt file."""
    if not path:
        return COCO_CLASSES

    from pathlib import Path
    import yaml

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Labels file not found: {p}")

    if p.suffix.lower() in {".yaml", ".yml"}:
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        names = data.get("names", {})
        if isinstance(names, dict):
            return tuple(str(names[k]) for k in sorted(names.keys(), key=int))
        if isinstance(names, list):
            return tuple(str(x) for x in names)
        raise ValueError(f"Unsupported 'names' format in {p}")

    return tuple(line.strip() for line in p.read_text(encoding="utf-8").splitlines() if line.strip())
