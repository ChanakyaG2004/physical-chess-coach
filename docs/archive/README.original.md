# ChessCoach

Clean restart for a physical-board chess coach.

## Current Goal

Start with the new 1080p camera only. Before adding chessboard detection, piece
detection, move tracking, or AI models, confirm:

- the correct camera index opens
- 1080p or 720p mode works
- latency is acceptable
- the whole board is visible with margin around all four edges
- the image is sharp enough under normal lighting

## Setup

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

## List Cameras

```bash
.venv/bin/python scripts/camera_raw.py --list-cameras
```

## Raw 1080p Preview

Try the new camera. If the old camera is index `0`, the new camera is often
index `1`.

```bash
.venv/bin/python scripts/camera_raw.py --camera 1 --width 1920 --height 1080 --fps 30
```

If the preview lags, test 720p:

```bash
.venv/bin/python scripts/camera_raw.py --camera 1 --width 1280 --height 720 --fps 30
```

Controls:

- `q` or `Esc`: quit
- `c`: save a frame to `captures/`
- `p`: print current camera properties

## Capture One Test Frame

```bash
.venv/bin/python scripts/capture_frame.py --camera 1 --width 1920 --height 1080 --fps 30
```

This saves a still image to `captures/` for inspection.

## First Board/Piece Overlay

After the raw camera preview looks good, run the starting-position board view:

```bash
.venv/bin/python scripts/board_start_position.py --camera 1 --width 1920 --height 1080 --fps 30
```

Click the four visible board corners in this order:

1. top-left
2. top-right
3. bottom-right
4. bottom-left

The second window shows a warped board with square labels and the standard
starting-piece labels. This is not a trained piece classifier yet. It verifies
that the camera, board geometry, orientation, and square mapping are correct
before collecting data for real piece recognition.

If White is at the top of the camera image:

```bash
.venv/bin/python scripts/board_start_position.py --camera 1 --white-side top
```

## AI Board Detection

The AI detector is a custom one-class YOLO model trained on your camera view.
The preferred workflow is to use OpenCV as a temporary auto-labeler, then train
YOLO from those labels.

Automatically collect labeled board images:

```bash
.venv/bin/python scripts/auto_collect_board_dataset.py --camera 1 --width 1920 --height 1080 --fps 30 --max-samples 50
```

The preview draws the OpenCV board label before saving it. Controls:

- `a`: toggle autosave
- `Space`: save one detected sample
- `q` or `Esc`: quit

Use the auto collector only while the green outline matches the real board. If
OpenCV labels the wrong object, press `a` to pause autosave, reposition the
camera/board, or use the manual fallback.

Manual fallback:

```bash
.venv/bin/python scripts/collect_board_dataset.py --camera 1 --width 1920 --height 1080 --fps 30
```

For each sample, click the board corners in this order:

1. top-left
2. top-right
3. bottom-right
4. bottom-left

Then press `Space` to save. Collect at least 30-50 samples:

- starting position
- a few moved pieces
- slightly different board positions
- slight lighting changes
- hands near, but not fully covering, the board

Train the detector:

```bash
.venv/bin/python scripts/train_board_detector.py --epochs 60 --device cpu
```

Run the live AI detector:

```bash
.venv/bin/python scripts/ai_board_preview.py --camera 1 --width 1920 --height 1080 --fps 30
```

If camera `1` is not the new webcam, use `--camera 2`.
