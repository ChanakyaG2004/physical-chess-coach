#!/usr/bin/env python3
"""Live AI chessboard detector preview."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


WINDOW_NAME = "ChessCoach AI board detector"
DEFAULT_MODEL_FILE = Path(__file__).resolve().parent.parent / "models" / "board_detector" / "train" / "weights" / "best.pt"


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


def require_yolo():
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
    parser.add_argument("--model-file", type=Path, default=DEFAULT_MODEL_FILE)
    parser.add_argument("--confidence", type=float, default=0.35)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--predict-every", type=int, default=3)
    return parser.parse_args()


def main() -> int:
    cv2 = require_cv2()
    YOLO = require_yolo()
    args = parse_args()
    if not args.model_file.exists():
        print(f"Missing model file: {args.model_file}")
        print("Train it first with: .venv/bin/python scripts/train_board_detector.py")
        return 2

    model = YOLO(str(args.model_file))
    cap = open_capture(args.camera, args.width, args.height, args.fps)
    if not cap.isOpened():
        print(f"Could not open camera index {args.camera}.", file=sys.stderr)
        return 3

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    print(f"Loaded AI board detector: {args.model_file}")
    print("Controls: q/Esc quit")

    frame_index = 0
    last_box: tuple[int, int, int, int, float] | None = None
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera frame read failed.", file=sys.stderr)
            break

        frame_index += 1
        if frame_index % max(args.predict_every, 1) == 0:
            results = model.predict(frame, verbose=False, imgsz=args.imgsz, conf=args.confidence)
            best_box = None
            best_confidence = 0.0
            for result in results:
                boxes = getattr(result, "boxes", None)
                if boxes is None or boxes.xyxy is None:
                    continue
                for xyxy, confidence in zip(boxes.xyxy, boxes.conf):
                    score = float(confidence)
                    if score > best_confidence:
                        best_confidence = score
                        best_box = xyxy.detach().cpu().numpy()
            if best_box is not None:
                x1, y1, x2, y2 = [int(round(value)) for value in best_box.tolist()]
                last_box = (x1, y1, x2, y2, best_confidence)
            else:
                last_box = None

        display = frame.copy()
        if last_box is not None:
            x1, y1, x2, y2, score = last_box
            cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 3, cv2.LINE_AA)
            cv2.putText(
                display,
                f"chessboard {score:.2f}",
                (x1, max(y1 - 12, 30)),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
        else:
            cv2.putText(
                display,
                "No AI board detection",
                (20, 42),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )

        cv2.imshow(WINDOW_NAME, display)
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break

    cap.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

