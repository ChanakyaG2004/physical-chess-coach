#!/usr/bin/env python3
"""Train a one-class YOLO model to detect the physical chessboard."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


DEFAULT_DATASET_DIR = Path(__file__).resolve().parent.parent / "datasets" / "chessboard_yolo"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent.parent / "models" / "board_detector"


def require_ultralytics():
    try:
        from ultralytics import YOLO
    except Exception as exc:  # pragma: no cover - only hit when setup is incomplete.
        print(
            "Ultralytics is not available. Install dependencies with:\n"
            "  .venv/bin/python -m pip install -r requirements.txt",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc
    return YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--base-model", default="yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def main() -> int:
    YOLO = require_ultralytics()
    args = parse_args()
    data_yaml = args.dataset_dir / "data.yaml"
    if not data_yaml.exists():
        print(f"Missing {data_yaml}. Collect samples first with scripts/collect_board_dataset.py")
        return 2

    train_images = list((args.dataset_dir / "images" / "train").glob("*.jpg"))
    val_images = list((args.dataset_dir / "images" / "val").glob("*.jpg"))
    if len(train_images) < 10 or len(val_images) < 2:
        print(
            "Dataset is very small. Collect at least 30-50 samples first "
            f"(current train={len(train_images)} val={len(val_images)})."
        )
        return 3

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.base_model)
    result = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(args.output_dir),
        name="train",
        exist_ok=True,
    )
    print(result)
    print(args.output_dir / "train" / "weights" / "best.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

