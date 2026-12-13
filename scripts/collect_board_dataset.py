#!/usr/bin/env python3
"""Collect a YOLO dataset for AI chessboard detection."""

from __future__ import annotations

import argparse
import random
import sys
from dataclasses import dataclass
from pathlib import Path


WINDOW_NAME = "ChessCoach AI board dataset"
DEFAULT_DATASET_DIR = Path(__file__).resolve().parent.parent / "datasets" / "chessboard_yolo"


def require_cv2_numpy():
    try:
        import cv2
        import numpy as np
    except Exception as exc:  # pragma: no cover - only hit when setup is incomplete.
        print(
            "OpenCV/NumPy are not available. Install dependencies with:\n"
            "  .venv/bin/python -m pip install -r requirements.txt",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc
    return cv2, np


@dataclass
class ManualLabel:
    points: list[tuple[int, int]]

    def clear(self) -> None:
        self.points.clear()

    @property
    def ready(self) -> bool:
        return len(self.points) == 4


def open_capture(camera: int, width: int | None, height: int | None, fps: int | None):
    cv2, _np = require_cv2_numpy()
    cap = cv2.VideoCapture(camera)
    if width is not None:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    if height is not None:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if fps is not None:
        cap.set(cv2.CAP_PROP_FPS, fps)
    return cap


def order_corners(points):
    _cv2, np = require_cv2_numpy()
    points = np.array(points, dtype="float32")
    sums = points.sum(axis=1)
    diffs = np.diff(points, axis=1).reshape(-1)
    return np.array(
        [
            points[np.argmin(sums)],
            points[np.argmin(diffs)],
            points[np.argmax(sums)],
            points[np.argmax(diffs)],
        ],
        dtype="float32",
    )


def yolo_box_from_points(points, width: int, height: int) -> tuple[float, float, float, float]:
    _cv2, np = require_cv2_numpy()
    corners = order_corners(points)
    x_min = float(np.clip(np.min(corners[:, 0]), 0, width - 1))
    x_max = float(np.clip(np.max(corners[:, 0]), 0, width - 1))
    y_min = float(np.clip(np.min(corners[:, 1]), 0, height - 1))
    y_max = float(np.clip(np.max(corners[:, 1]), 0, height - 1))
    box_width = max(1.0, x_max - x_min)
    box_height = max(1.0, y_max - y_min)
    x_center = x_min + (box_width / 2.0)
    y_center = y_min + (box_height / 2.0)
    return (
        x_center / width,
        y_center / height,
        box_width / width,
        box_height / height,
    )


def write_dataset_yaml(dataset_dir: Path) -> None:
    dataset_dir.mkdir(parents=True, exist_ok=True)
    (dataset_dir / "data.yaml").write_text(
        "\n".join(
            [
                f"path: {dataset_dir.resolve()}",
                "train: images/train",
                "val: images/val",
                "names:",
                "  0: chessboard",
                "",
            ]
        ),
        encoding="utf-8",
    )


def sample_counts(dataset_dir: Path) -> tuple[int, int]:
    train = len(list((dataset_dir / "images" / "train").glob("*.jpg")))
    val = len(list((dataset_dir / "images" / "val").glob("*.jpg")))
    return train, val


def save_sample(frame, label: ManualLabel, dataset_dir: Path, val_probability: float) -> Path:
    cv2, _np = require_cv2_numpy()
    split = "val" if random.random() < val_probability else "train"
    image_dir = dataset_dir / "images" / split
    label_dir = dataset_dir / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    train_count, val_count = sample_counts(dataset_dir)
    index = train_count + val_count + 1
    stem = f"board_{index:05d}"
    image_path = image_dir / f"{stem}.jpg"
    label_path = label_dir / f"{stem}.txt"

    height, width = frame.shape[:2]
    x_center, y_center, box_width, box_height = yolo_box_from_points(label.points, width, height)
    cv2.imwrite(str(image_path), frame)
    label_path.write_text(
        f"0 {x_center:.6f} {y_center:.6f} {box_width:.6f} {box_height:.6f}\n",
        encoding="utf-8",
    )
    write_dataset_yaml(dataset_dir)
    return image_path


def draw_label(frame, label: ManualLabel) -> None:
    cv2, _np = require_cv2_numpy()
    for index, point in enumerate(label.points):
        cv2.circle(frame, point, 8, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(
            frame,
            str(index + 1),
            (point[0] + 10, point[1] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
    if label.ready:
        corners = order_corners(label.points).astype("int32")
        for start, end in zip(corners, [*corners[1:], corners[0]]):
            cv2.line(frame, tuple(start), tuple(end), (0, 255, 0), 2, cv2.LINE_AA)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--val-probability", type=float, default=0.2)
    return parser.parse_args()


def main() -> int:
    cv2, _np = require_cv2_numpy()
    args = parse_args()
    cap = open_capture(args.camera, args.width, args.height, args.fps)
    if not cap.isOpened():
        print(f"Could not open camera index {args.camera}.", file=sys.stderr)
        return 2

    label = ManualLabel(points=[])

    def on_click(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if label.ready:
            label.clear()
        label.points.append((x, y))
        print(f"Point {len(label.points)}/4: {(x, y)}")
        if label.ready:
            print("Label ready. Press Space to save this frame, or r to relabel.")

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW_NAME, on_click)
    write_dataset_yaml(args.dataset_dir)
    print("Click board corners: top-left, top-right, bottom-right, bottom-left.")
    print("Controls: Space save sample | r reset label | q/Esc quit")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera frame read failed.", file=sys.stderr)
            break

        preview = frame.copy()
        draw_label(preview, label)
        train_count, val_count = sample_counts(args.dataset_dir)
        cv2.putText(
            preview,
            f"samples train={train_count} val={val_count}",
            (20, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.imshow(WINDOW_NAME, preview)

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break
        if key == ord("r"):
            label.clear()
            print("Label reset. Click four board corners again.")
        elif key == ord(" "):
            if not label.ready:
                print("Click four board corners before saving.")
                continue
            image_path = save_sample(frame, label, args.dataset_dir, args.val_probability)
            print(f"Saved {image_path}")

    cap.release()
    cv2.destroyAllWindows()
    write_dataset_yaml(args.dataset_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

