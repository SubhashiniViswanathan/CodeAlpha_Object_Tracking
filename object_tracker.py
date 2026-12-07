import argparse
import os
import cv2
import numpy as np


def create_sample_video(output_path="sample_input.mp4", width=640, height=480, fps=20, seconds=5):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    total_frames = fps * seconds

    for i in range(total_frames):
        frame = np.full((height, width, 3), (40, 40, 40), dtype=np.uint8)
        x1 = 50 + (i * 6) % (width - 170)
        y1 = 160
        x2 = x1 + 100
        y2 = y1 + 100
        cv2.rectangle(frame, (x1, y1), (x2, y2), (200, 200, 200), -1)
        cv2.putText(frame, "Target", (x1 + 15, y1 + 55), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        writer.write(frame)

    writer.release()
    return output_path


def run_yolo_tracking(cap, writer, model_path):
    from ultralytics import YOLO

    model = YOLO(model_path)
    tracked_ids = set()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model.track(frame, persist=True, verbose=False)

        if results and results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            ids = results[0].boxes.id.int().cpu().tolist()
            cls_ids = results[0].boxes.cls.int().cpu().tolist()
            confs = results[0].boxes.conf.cpu().numpy()
            names = results[0].names

            for box, track_id, cls_id, conf in zip(boxes, ids, cls_ids, confs):
                tracked_ids.add(track_id)
                x1, y1, x2, y2 = map(int, box)
                label = f"ID:{track_id} {names[cls_id]} {conf:.2f}"

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)
                cv2.putText(
                    frame,
                    label,
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 0),
                    2,
                )

        writer.write(frame)

    print(f"Tracked IDs found: {sorted(tracked_ids)}")


def run_opencv_fallback(cap, writer):
    bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=100, varThreshold=40, detectShadows=False)
    track_id = 1

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        fg_mask = bg_subtractor.apply(frame)
        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            if cv2.contourArea(cnt) > 800:
                x, y, w, h = cv2.boundingRect(cnt)
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 220, 0), 2)
                cv2.putText(
                    frame,
                    f"ID:{track_id} object",
                    (x, max(20, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 0),
                    2,
                )

        writer.write(frame)


def run_detection_and_tracking(source="myvideo.mp4", model_name="yolov8n.pt", output_path="tracked_output.mp4"):
    if not os.path.exists(source):
        if source == "myvideo.mp4":
            print("myvideo.mp4 not found in folder. Creating sample_input.mp4 for testing...")
            source = create_sample_video("sample_input.mp4")
        else:
            raise FileNotFoundError(f"Video file not found: {source}")

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {source}. Make sure it is a valid video like myvideo.mp4.")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 20.0

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    print(f"Processing video: {source}")

    if os.path.exists(model_name):
        print(f"Using local YOLO model: {model_name}")
        run_yolo_tracking(cap, writer, model_name)
    else:
        print("Local yolov8n.pt not found. Running OpenCV motion detection & tracking...")
        run_opencv_fallback(cap, writer)

    cap.release()
    writer.release()
    print(f"Done! Saved tracked video to '{output_path}'.")


def main():
    parser = argparse.ArgumentParser(description="Object Detection and Tracking")
    parser.add_argument("--source", type=str, default="myvideo.mp4", help="Input video path (default: myvideo.mp4)")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="Local YOLO weights path")
    parser.add_argument("--output", type=str, default="tracked_output.mp4", help="Output video path")
    args = parser.parse_args()

    run_detection_and_tracking(source=args.source, model_name=args.model, output_path=args.output)


if __name__ == "__main__":
    main()
