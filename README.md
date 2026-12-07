# Object Detection and Tracking

Built with **Python**, **OpenCV**, **NumPy**, and **Ultralytics YOLOv8** for the **CodeAlpha Artificial Intelligence Internship (Task 4)**. Processes video files to detect moving or target objects, assign tracking IDs, and save the annotated output to `tracked_output.mp4`.

## Features
- **Video Processing:** Reads input video frames via OpenCV (`cv2.VideoCapture`) and writes annotated output (`tracked_output.mp4`).
- **Dual Detection & Tracking Pipeline:** Uses local `yolov8n.pt` weights with YOLOv8 tracking when available, with an automatic OpenCV background subtraction and contour motion tracking fallback when model weights are not present locally.
- **CLI Support:** Accepts custom video paths via `--source` and output filenames via `--output`.

## Project Files
- `object_tracker.py` — Main object detection and tracking script.
- `tracked_output.mp4` — Generated output video with tracking boxes and IDs.
- `requirements.txt` — Python dependencies.
- `README.md` — Project overview and usage instructions.

## How to Run
1. Install dependencies:
   ```bash
   py -m pip install -r requirements.txt