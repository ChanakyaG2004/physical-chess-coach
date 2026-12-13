#!/usr/bin/env python3
"""Live board calibration with starting-position piece labels."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path


WINDOW_NAME = "ChessCoach board setup"
WARP_WINDOW_NAME = "ChessCoach warped board"
CAPTURE_DIR = Path(__file__).resolve().parent.parent / "captures"
WARP_SIZE = 800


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
class ManualBoard:
    points: list[tuple[int, int]]

    def clear(self) -> None:
        self.points.clear()

    @property
    def ready(self) -> bool:
        return len(self.points) == 4


STARTING_PIECES = {
    "a8": "black rook",
    "b8": "black knight",
    "c8": "black bishop",
    "d8": "black queen",
    "e8": "black king",
    "f8": "black bishop",
    "g8": "black knight",
    "h8": "black rook",
    "a7": "black pawn",
    "b7": "black pawn",
    "c7": "black pawn",
    "d7": "black pawn",
    "e7": "black pawn",
    "f7": "black pawn",
    "g7": "black pawn",
    "h7": "black pawn",
    "a2": "white pawn",
    "b2": "white pawn",
    "c2": "white pawn",
    "d2": "white pawn",
    "e2": "white pawn",
    "f2": "white pawn",
    "g2": "white pawn",
    "h2": "white pawn",
    "a1": "white rook",
    "b1": "white knight",
    "c1": "white bishop",
    "d1": "white queen",
    "e1": "white king",
    "f1": "white bishop",
    "g1": "white knight",
    "h1": "white rook",
}

PIECE_SYMBOLS = {
    "white king": "K",
    "white queen": "Q",
    "white rook": "R",
    "white bishop": "B",
    "white knight": "N",
    "white pawn": "P",
    "black king": "k",
    "black queen": "q",
    "black rook": "r",
    "black bishop": "b",
    "black knight": "n",
    "black pawn": "p",
}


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


def warp_board(frame, corners):
    cv2, np = require_cv2_numpy()
    destination = np.array(
        [
            [0, 0],
            [WARP_SIZE - 1, 0],
            [WARP_SIZE - 1, WARP_SIZE - 1],
            [0, WARP_SIZE - 1],
        ],
        dtype="float32",
    )
    matrix = cv2.getPerspectiveTransform(order_corners(corners), destination)
    return cv2.warpPerspective(frame, matrix, (WARP_SIZE, WARP_SIZE))


def square_name(row: int, column: int, white_side: str) -> str:
    files = "abcdefgh"
    if white_side == "bottom":
        return f"{files[column]}{8 - row}"
    return f"{files[7 - column]}{row + 1}"


def draw_grid_and_labels(warped, white_side: str) -> None:
    cv2, _np = require_cv2_numpy()
    square = WARP_SIZE // 8
    for index in range(9):
        pos = index * square
        cv2.line(warped, (pos, 0), (pos, WARP_SIZE), (70, 210, 255), 1, cv2.LINE_AA)
        cv2.line(warped, (0, pos), (WARP_SIZE, pos), (70, 210, 255), 1, cv2.LINE_AA)

    for row in range(8):
        for column in range(8):
            name = square_name(row, column, white_side)
            x = column * square
            y = row * square
            cv2.putText(
                warped,
                name,
                (x + 8, y + 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            piece = STARTING_PIECES.get(name)
            if piece is None:
                continue
            symbol = PIECE_SYMBOLS[piece]
            color = (245, 245, 245) if piece.startswith("white") else (20, 20, 20)
            outline = (20, 20, 20) if piece.startswith("white") else (245, 245, 245)
            center_x = x + square // 2
            center_y = y + square // 2 + 12
            cv2.putText(
                warped,
                symbol,
                (center_x - 17, center_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.7,
                outline,
                5,
                cv2.LINE_AA,
            )
            cv2.putText(
                warped,
                symbol,
                (center_x - 17, center_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.7,
                color,
                2,
                cv2.LINE_AA,
            )


def draw_manual_points(frame, board: ManualBoard) -> None:
    cv2, _np = require_cv2_numpy()
    for index, point in enumerate(board.points):
        cv2.circle(frame, point, 7, (0, 255, 255), 2, cv2.LINE_AA)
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
    if board.ready:
        corners = order_corners(board.points).astype("int32")
        for start, end in zip(corners, [*corners[1:], corners[0]]):
            cv2.line(frame, tuple(start), tuple(end), (0, 255, 0), 2, cv2.LINE_AA)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument(
        "--white-side",
        choices=("bottom", "top"),
        default="bottom",
        help="Where White sits in the camera image after calibration.",
    )
    return parser.parse_args()


def main() -> int:
    cv2, np = require_cv2_numpy()
    args = parse_args()
    cap = open_capture(args.camera, args.width, args.height, args.fps)
    if not cap.isOpened():
        print(f"Could not open camera index {args.camera}.", file=sys.stderr)
        return 2

    board = ManualBoard(points=[])

    def on_click(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if board.ready:
            board.clear()
        board.points.append((x, y))
        print(f"Point {len(board.points)}/4: {(x, y)}")
        if board.ready:
            print("Board calibrated. Press r to reset points if the grid is wrong.")

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.namedWindow(WARP_WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW_NAME, on_click)
    print("Click board corners: top-left, top-right, bottom-right, bottom-left.")
    print("Controls: q/Esc quit | r reset calibration")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera frame read failed.", file=sys.stderr)
            break

        display = frame.copy()
        draw_manual_points(display, board)
        cv2.imshow(WINDOW_NAME, display)

        if board.ready:
            warped = warp_board(frame, board.points)
            draw_grid_and_labels(warped, args.white_side)
        else:
            warped = np.zeros((WARP_SIZE, WARP_SIZE, 3), dtype=np.uint8)
            cv2.putText(
                warped,
                "Click 4 board corners",
                (190, WARP_SIZE // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
        cv2.imshow(WARP_WINDOW_NAME, warped)

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break
        if key == ord("r"):
            board.clear()
            print("Calibration reset. Click four board corners again.")

    cap.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

