"""Train and export a tiny pure-PyTorch binary crop classifier (drone vs not_drone).

Uses an ImageFolder-style directory layout:
    <data>/train/drone/*.jpg
    <data>/train/not_drone/*.jpg
    <data>/val/drone/*.jpg
    <data>/val/not_drone/*.jpg

Outputs a static ONNX model usable with ``edge_cv.fp_filter.OnnxCropFilter``.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def build_tiny_cnn():
    """Return a compact (~65k param) PyTorch CNN returning a single logit."""
    import torch.nn as nn

    return nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
        nn.BatchNorm2d(16),
        nn.ReLU(inplace=True),
        nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(inplace=True),
        nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
        nn.BatchNorm2d(64),
        nn.ReLU(inplace=True),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(64, 1),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train tiny PyTorch drone crop filter.")
    parser.add_argument("--data", required=True, type=Path, help="Dataset root with train/val")
    parser.add_argument("--out", type=Path, default=Path("models/fp_filter_64.onnx"))
    parser.add_argument("--imgsz", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms

    tf_train = transforms.Compose(
        [
            transforms.Resize((args.imgsz, args.imgsz)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.3, contrast=0.3),
            transforms.ToTensor(),
        ]
    )
    tf_val = transforms.Compose(
        [transforms.Resize((args.imgsz, args.imgsz)), transforms.ToTensor()]
    )

    train_ds = datasets.ImageFolder(args.data / "train", transform=tf_train)
    val_ds = datasets.ImageFolder(args.data / "val", transform=tf_val)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=2)

    # Identify positive class index ("drone")
    pos_idx = train_ds.class_to_idx.get("drone", 1)
    model = build_tiny_cnn()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    criterion = nn.BCEWithLogitsLoss()

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for imgs, labels in train_loader:
            targets = (labels == pos_idx).float().unsqueeze(1)
            optimizer.zero_grad()
            loss = criterion(model(imgs), targets)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(imgs)

        model.eval()
        correct = total = 0
        with torch.inference_mode():
            for imgs, labels in val_loader:
                targets = (labels == pos_idx).float().unsqueeze(1)
                preds = (torch.sigmoid(model(imgs)) >= 0.5).float()
                correct += int((preds == targets).sum().item())
                total += len(imgs)
        acc = correct / total if total else 0.0
        print(f"Epoch {epoch:02d}/{args.epochs} | loss={total_loss / max(1, len(train_ds)):.4f} | val_acc={acc:.3f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    dummy = torch.rand(1, 3, args.imgsz, args.imgsz)
    torch.onnx.export(
        model,
        dummy,
        str(args.out),
        input_names=["image"],
        output_names=["logit"],
        opset_version=17,
    )
    print(f"Exported ONNX crop filter -> {args.out}")


if __name__ == "__main__":
    main()
