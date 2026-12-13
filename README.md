# Physical Chess Coach

A camera-based chessboard prototype that starts with reliable live video, board calibration, and square mapping before attempting piece recognition or coaching.

## Implemented workflows

- Enumerate cameras and preview 1080p or 720p video.
- Save test frames to inspect focus, lighting, and framing.
- Click four board corners to create a perspective-corrected board view.
- Overlay square coordinates and standard starting-position labels.
- Collect manually or automatically labeled board images.
- Train and preview a one-class YOLO board detector after collecting a dataset.

## Stack

Python, OpenCV, NumPy, and Ultralytics YOLO. A webcam with a clear view of the entire board is required for the camera workflows.

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/camera_raw.py --list-cameras
python scripts/camera_raw.py --camera 1 --width 1920 --height 1080 --fps 30
```

Choose the camera index from the enumeration output. macOS may ask for camera permission. If preview latency is high, try `--width 1280 --height 720`.

For the board overlay:

```bash
python scripts/board_start_position.py --camera 1
```

Click the top-left, top-right, bottom-right, and bottom-left corners in that order. If White is at the top of the image, add `--white-side top`.

## Data collection and training

The [original workflow guide](docs/archive/README.original.md) covers frame capture, board-label collection, training, and live detector preview. Those steps require you to collect a dataset first. Dataset images and trained board weights are not supplied in this archive.

## Status and limitations

The starting-position overlay shows configured labels; it is not a trained piece classifier. Complete piece recognition, reliable move tracking, engine analysis, and chess coaching are future work. The current project is a foundation for those capabilities.
