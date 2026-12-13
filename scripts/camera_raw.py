#!/usr/bin/env python3
"""Raw camera preview for validating the new ChessCoach camera."""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path


WINDOW_NAME = "ChessCoach raw camera"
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


def print_camera_properties(cap) -> None:
    cv2 = require_cv2()
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    exposure = cap.get(cv2.CAP_PROP_EXPOSURE)
    gain = cap.get(cv2.CAP_PROP_GAIN)
    brightness = cap.get(cv2.CAP_PROP_BRIGHTNESS)
    contrast = cap.get(cv2.CAP_PROP_CONTRAST)
    print(
        "Camera properties:",
        f"{width}x{height}",
        f"@ {fps:.1f} FPS",
        f"exposure={exposure:.2f}",
        f"gain={gain:.2f}",
        f"brightness={brightness:.2f}",
        f"contrast={contrast:.2f}",
    )


def save_frame(frame, capture_dir: Path) -> Path:
    cv2 = require_cv2()
    capture_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("camera_test_%Y%m%d_%H%M%S")
    path = capture_dir / f"{stamp}.jpg"
    cv2.imwrite(str(path), frame)
    return path


def probe_cameras(max_camera_index: int) -> list[int]:
    cv2 = require_cv2()
    cameras: list[int] = []
    for index in range(max_camera_index + 1):
        cap = cv2.VideoCapture(index)
        ok = cap.isOpened()
        if ok:
            grabbed, _frame = cap.read()
            if grabbed:
                cameras.append(index)
        cap.release()
    return cameras


def run_preview(args: argparse.Namespace) -> int:
    cv2 = require_cv2()
    cap = open_capture(args.camera, args.width, args.height, args.fps)
    if not cap.isOpened():
        print(f"Could not open camera index {args.camera}. Try --list-cameras.", file=sys.stderr)
        return 2

    ok, frame = cap.read()
    if not ok:
        cap.release()
        print("Camera opened, but no frames were received.", file=sys.stderr)
        return 3

    print_camera_properties(cap)
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    last_time = time.monotonic()
    smoothed_fps = 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera frame read failed.", file=sys.stderr)
            break

        now = time.monotonic()
        instant_fps = 1.0 / max(now - last_time, 1e-6)
        last_time = now
        smoothed_fps = instant_fps if smoothed_fps == 0.0 else (0.9 * smoothed_fps) + (0.1 * instant_fps)

        display = frame.copy()
        cv2.putText(
            display,
            f"{display.shape[1]}x{display.shape[0]}  {smoothed_fps:.1f} FPS",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.imshow(WINDOW_NAME, display)

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break
        if key == ord("c"):
            path = save_frame(frame, args.capture_dir)
            print(f"Saved {path}")
        elif key == ord("p"):
            print_camera_properties(cap)

    cap.release()
    cv2.destroyAllWindows()
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="Camera index to open.")
    parser.add_argument("--width", type=int, default=1920, help="Requested camera width.")
    parser.add_argument("--height", type=int, default=1080, help="Requested camera height.")
    parser.add_argument("--fps", type=int, default=30, help="Requested camera FPS.")
    parser.add_argument("--capture-dir", type=Path, default=CAPTURE_DIR)
    parser.add_argument("--list-cameras", action="store_true", help="List camera indexes that respond.")
    parser.add_argument("--max-camera-index", type=int, default=5)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.list_cameras:
        cameras = probe_cameras(args.max_camera_index)
        if cameras:
            print("Available camera indexes:", ", ".join(str(index) for index in cameras))
        else:
            print("No cameras responded.")
        return 0
    return run_preview(args)


if __name__ == "__main__":
    raise SystemExit(main())
