#!/usr/bin/env python3
"""Capture one raw frame from a selected camera."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path


CAPTURE_DIR = Path(__file__).resolve().parent.parent / "captures"


def require_cv2():
    try:
        import cv2
    except Exception as exc:  # pragma: no cover - only hit when setup is incomplete.
        print(
            "OpenCV is not available. Install dependencies with:\n"
            "  .venv/bin/python -m pip install -r requirements.txt",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc
    return cv2


def open_capture(camera: int, width: int | None, height: int | None, fps: int | None):
    cv2 = require_cv2()
    cap = cv2.VideoCapture(camera)
    if width is not None:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    if height is not None:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if fps is not None:
        cap.set(cv2.CAP_PROP_FPS, fps)
    return cap


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--warmup-frames", type=int, default=10)
    parser.add_argument("--capture-dir", type=Path, default=CAPTURE_DIR)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cv2 = require_cv2()
    cap = open_capture(args.camera, args.width, args.height, args.fps)
    if not cap.isOpened():
        print(f"Could not open camera index {args.camera}.", file=sys.stderr)
        return 2

    frame = None
    for _index in range(max(args.warmup_frames, 1)):
        ok, candidate = cap.read()
        if ok:
            frame = candidate

    cap.release()

    if frame is None:
        print("Camera frame read failed.", file=sys.stderr)
        return 3

    args.capture_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("camera_test_%Y%m%d_%H%M%S")
    path = args.capture_dir / f"{stamp}.jpg"
    cv2.imwrite(str(path), frame)
    print(path)
    print(f"Captured {frame.shape[1]}x{frame.shape[0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
