#!/usr/bin/env python3
"""Automatically collect YOLO board samples using OpenCV as the labeler."""

from __future__ import annotations

import argparse
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path


WINDOW_NAME = "ChessCoach OpenCV auto dataset"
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
class BoardDetection:
    corners: object
    confidence: float
    method: str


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


def detect_from_chessboard_pattern(gray) -> BoardDetection | None:
    cv2, np = require_cv2_numpy()
    pattern_size = (7, 7)
    flags = cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY | cv2.CALIB_CB_NORMALIZE_IMAGE
    found, corners = cv2.findChessboardCornersSB(gray, pattern_size, flags)
    if not found or corners is None:
        return None

    grid = corners.reshape(7, 7, 2).astype("float32")
    top_left_inner = grid[0, 0]
    top_right_inner = grid[0, 6]
    bottom_left_inner = grid[6, 0]
    bottom_right_inner = grid[6, 6]

    x_step_top = (top_right_inner - top_left_inner) / 6.0
    x_step_bottom = (bottom_right_inner - bottom_left_inner) / 6.0
    y_step_left = (bottom_left_inner - top_left_inner) / 6.0
    y_step_right = (bottom_right_inner - top_right_inner) / 6.0

    outer = np.array(
        [
            top_left_inner - x_step_top - y_step_left,
            top_right_inner + x_step_top - y_step_right,
            bottom_right_inner + x_step_bottom + y_step_right,
            bottom_left_inner - x_step_bottom + y_step_left,
        ],
        dtype="float32",
    )
    return BoardDetection(corners=order_corners(outer), confidence=0.95, method="checkerboard")


def detect_from_contours(frame) -> BoardDetection | None:
    cv2, np = require_cv2_numpy()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 40, 120)
    edges = cv2.dilate(edges, np.ones((3, 3), dtype=np.uint8), iterations=1)
    contours, _hierarchy = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    image_area = frame.shape[0] * frame.shape[1]
    best: tuple[float, object] | None = None
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < image_area * 0.08:
            continue
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.03 * perimeter, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        points = approx.reshape(4, 2).astype("float32")
        rect_area = cv2.contourArea(points)
        if rect_area <= 0:
            continue
        x, y, w, h = cv2.boundingRect(points.astype("int32"))
        aspect = w / max(h, 1)
        if not 0.65 <= aspect <= 1.55:
            continue
        extent = rect_area / max(w * h, 1)
        score = (rect_area / image_area) * extent
        if best is None or score > best[0]:
            best = (score, points)

    if best is None:
        return None
    score, points = best
    confidence = min(0.85, max(0.35, score * 3.0))
    return BoardDetection(corners=order_corners(points), confidence=confidence, method="contour")


def detect_board(frame) -> BoardDetection | None:
    cv2, _np = require_cv2_numpy()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    pattern = detect_from_chessboard_pattern(gray)
    if pattern is not None:
        return pattern
    return detect_from_contours(frame)


def yolo_box_from_corners(corners, width: int, height: int) -> tuple[float, float, float, float]:
    _cv2, np = require_cv2_numpy()
    corners = order_corners(corners)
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


def save_sample(frame, detection: BoardDetection, dataset_dir: Path, val_probability: float) -> Path:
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
    x_center, y_center, box_width, box_height = yolo_box_from_corners(detection.corners, width, height)
    cv2.imwrite(str(image_path), frame)
    label_path.write_text(
        f"0 {x_center:.6f} {y_center:.6f} {box_width:.6f} {box_height:.6f}\n",
        encoding="utf-8",
    )
    write_dataset_yaml(dataset_dir)
    return image_path


def draw_detection(frame, detection: BoardDetection | None) -> None:
    cv2, np = require_cv2_numpy()
    if detection is None:
        cv2.putText(
            frame,
            "No OpenCV board detection",
            (20, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
        return

    corners = order_corners(detection.corners).astype("int32")
    for start, end in zip(corners, [*corners[1:], corners[0]]):
        cv2.line(frame, tuple(start), tuple(end), (0, 255, 0), 3, cv2.LINE_AA)
    x, y, w, h = cv2.boundingRect(corners)
    cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 180, 0), 2, cv2.LINE_AA)
    cv2.putText(
        frame,
        f"{detection.method} {detection.confidence:.2f}",
        (x, max(y - 12, 30)),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )


def corners_are_stable(previous, current, max_motion: float) -> bool:
    _cv2, np = require_cv2_numpy()
    if previous is None:
        return True
    previous = order_corners(previous)
    current = order_corners(current)
    motion = np.linalg.norm(previous - current, axis=1).mean()
    return bool(motion <= max_motion)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--val-probability", type=float, default=0.2)
    parser.add_argument("--interval", type=float, default=1.0, help="Seconds between saved samples.")
    parser.add_argument("--max-samples", type=int, default=50)
    parser.add_argument("--min-confidence", type=float, default=0.35)
    parser.add_argument("--stable-frames", type=int, default=8)
    parser.add_argument("--max-corner-motion", type=float, default=8.0)
    parser.add_argument(
        "--start-paused",
        action="store_true",
        help="Start with auto-saving paused. Press a to toggle.",
    )
    return parser.parse_args()


def main() -> int:
    cv2, _np = require_cv2_numpy()
    args = parse_args()
    cap = open_capture(args.camera, args.width, args.height, args.fps)
    if not cap.isOpened():
        print(f"Could not open camera index {args.camera}.", file=sys.stderr)
        return 2

    write_dataset_yaml(args.dataset_dir)
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    print("Controls: a toggle autosave | Space save once | q/Esc quit")

    autosave = not args.start_paused
    stable_count = 0
    previous_corners = None
    last_save_time = 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera frame read failed.", file=sys.stderr)
            break

        detection = detect_board(frame)
        can_save = False
        if detection is not None and detection.confidence >= args.min_confidence:
            if corners_are_stable(previous_corners, detection.corners, args.max_corner_motion):
                stable_count += 1
            else:
                stable_count = 1
            previous_corners = detection.corners
            can_save = stable_count >= args.stable_frames
        else:
            stable_count = 0
            previous_corners = None

        train_count, val_count = sample_counts(args.dataset_dir)
        total_count = train_count + val_count
        now = time.monotonic()
        if (
            autosave
            and can_save
            and total_count < args.max_samples
            and now - last_save_time >= args.interval
            and detection is not None
        ):
            image_path = save_sample(frame, detection, args.dataset_dir, args.val_probability)
            last_save_time = now
            print(f"Saved {image_path}")

        preview = frame.copy()
        draw_detection(preview, detection)
        status = (
            f"autosave={'on' if autosave else 'off'} "
            f"stable={stable_count}/{args.stable_frames} "
            f"samples={total_count}/{args.max_samples}"
        )
        cv2.putText(
            preview,
            status,
            (20, preview.shape[0] - 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.imshow(WINDOW_NAME, preview)

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break
        if key == ord("a"):
            autosave = not autosave
            print(f"Autosave {'on' if autosave else 'off'}.")
        elif key == ord(" "):
            if detection is None:
                print("No OpenCV board detection to save.")
            else:
                image_path = save_sample(frame, detection, args.dataset_dir, args.val_probability)
                last_save_time = now
                print(f"Saved {image_path}")

        if total_count >= args.max_samples:
            autosave = False

    cap.release()
    cv2.destroyAllWindows()
    write_dataset_yaml(args.dataset_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

