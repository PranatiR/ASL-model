import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch
from PIL import Image

from asl_model import EVAL_TRANSFORMS, build_model, get_device


DEFAULT_MODEL_PATH = "artifacts/best_hand_sign_model.pt"
DEFAULT_CLASS_NAMES_PATH = "artifacts/class_names.json"
DATASET_IMAGE_SIZE = 400


def load_class_names(path: str) -> list[str]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def load_trained_model(model_path: str, class_names: Sequence[str], device: torch.device) -> torch.nn.Module:
    model = build_model(num_classes=len(class_names))
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device).eval()
    return model


def isolate_hand_on_black(frame_bgr: np.ndarray) -> np.ndarray:
    """Approximate the segmented black-background style used by the training set."""
    blurred = cv2.GaussianBlur(frame_bgr, (5, 5), 0)

    ycrcb = cv2.cvtColor(blurred, cv2.COLOR_BGR2YCrCb)
    lower_ycrcb = np.array([0, 133, 77], dtype=np.uint8)
    upper_ycrcb = np.array([255, 173, 127], dtype=np.uint8)
    mask_ycrcb = cv2.inRange(ycrcb, lower_ycrcb, upper_ycrcb)

    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    lower_hsv_1 = np.array([0, 20, 40], dtype=np.uint8)
    upper_hsv_1 = np.array([25, 255, 255], dtype=np.uint8)
    lower_hsv_2 = np.array([160, 20, 40], dtype=np.uint8)
    upper_hsv_2 = np.array([180, 255, 255], dtype=np.uint8)
    mask_hsv = cv2.bitwise_or(
        cv2.inRange(hsv, lower_hsv_1, upper_hsv_1),
        cv2.inRange(hsv, lower_hsv_2, upper_hsv_2),
    )

    mask = cv2.bitwise_and(mask_ycrcb, mask_hsv)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.dilate(mask, kernel, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    clean_mask = np.zeros_like(mask)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) > 500:
            cv2.drawContours(clean_mask, [largest], -1, 255, thickness=cv2.FILLED)
    else:
        clean_mask = mask

    black = np.zeros_like(frame_bgr)
    return cv2.bitwise_and(frame_bgr, frame_bgr, mask=clean_mask) if contours else black


def create_handpose_detector():
    try:
        import mediapipe as mp
    except ImportError as exc:
        raise RuntimeError(
            "MediaPipe is required for --preprocess handpose. "
            "Install it with: pip install mediapipe"
        ) from exc

    return mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    )


def isolate_hand_with_handpose(frame_bgr: np.ndarray, hands_detector) -> np.ndarray:
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    results = hands_detector.process(frame_rgb)
    black = np.zeros_like(frame_bgr)

    if not results.multi_hand_landmarks:
        return black

    height, width = frame_bgr.shape[:2]
    points = []
    for landmark in results.multi_hand_landmarks[0].landmark:
        x = int(np.clip(landmark.x * width, 0, width - 1))
        y = int(np.clip(landmark.y * height, 0, height - 1))
        points.append([x, y])

    points_array = np.asarray(points, dtype=np.int32)
    hull = cv2.convexHull(points_array)

    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull, 255)
    kernel = np.ones((25, 25), np.uint8)
    mask = cv2.dilate(mask, kernel, iterations=1)
    mask = cv2.GaussianBlur(mask, (15, 15), 0)

    return cv2.bitwise_and(frame_bgr, frame_bgr, mask=mask)


def prepare_model_input(frame_bgr: np.ndarray, preprocess: str, hands_detector=None) -> np.ndarray:
    if preprocess == "black":
        frame_bgr = isolate_hand_on_black(frame_bgr)
    elif preprocess == "handpose":
        frame_bgr = isolate_hand_with_handpose(frame_bgr, hands_detector)
    return cv2.resize(frame_bgr, (DATASET_IMAGE_SIZE, DATASET_IMAGE_SIZE), interpolation=cv2.INTER_AREA)


def save_frame(save_dir: Path, frame: np.ndarray, prediction: str, confidence: float) -> Path:
    save_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    safe_prediction = prediction.replace("/", "_").replace("\\", "_")
    filename = f"{timestamp}_{safe_prediction}_{confidence * 100:.1f}.jpg"
    path = save_dir / filename
    cv2.imwrite(str(path), frame)
    return path


def predict_frame(
    frame_bgr: np.ndarray,
    model: torch.nn.Module,
    class_names: Sequence[str],
    device: torch.device,
) -> tuple[str, float, list[tuple[str, float]]]:
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(frame_rgb)
    tensor = EVAL_TRANSFORMS(image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

    top_indices = np.argsort(probs)[-3:][::-1]
    top3 = [(class_names[int(i)], float(probs[i])) for i in top_indices]
    prediction, confidence = top3[0]
    return prediction, confidence, top3


def draw_overlay(
    frame: np.ndarray,
    roi: tuple[int, int, int, int],
    prediction: str,
    confidence: float,
    top3: Sequence[tuple[str, float]],
) -> None:
    x1, y1, x2, y2 = roi
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    cv2.rectangle(frame, (0, 0), (frame.shape[1], 115), (0, 0, 0), -1)
    cv2.putText(
        frame,
        f"Prediction: {prediction.upper()}  ({confidence * 100:.1f}%)",
        (20, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        "Put your hand inside the green box. Press Q to quit.",
        (20, 72),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    top_text = "Top 3: " + " | ".join(f"{name.upper()} {score * 100:.1f}%" for name, score in top3)
    cv2.putText(
        frame,
        top_text,
        (20, 102),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (200, 220, 255),
        2,
        cv2.LINE_AA,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test the trained ASL model with a webcam.")
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH, help="Path to the trained .pt model.")
    parser.add_argument("--classes", default=DEFAULT_CLASS_NAMES_PATH, help="Path to class_names.json.")
    parser.add_argument("--camera", type=int, default=0, help="Camera index. Try 1 if 0 does not work.")
    parser.add_argument("--roi-size", type=int, default=320, help="Size of the square hand region.")
    parser.add_argument("--skip-frames", type=int, default=2, help="Run prediction every N frames.")
    parser.add_argument(
        "--preprocess",
        choices=("black", "raw", "handpose"),
        default="black",
        help="Use skin mask, raw center crop, or MediaPipe handpose before prediction.",
    )
    parser.add_argument(
        "--hide-processed",
        action="store_true",
        help="Do not show the processed 400x400 image sent toward the model.",
    )
    parser.add_argument("--save-dir", default="camera_frames", help="Folder for saved processed frames.")
    parser.add_argument(
        "--autosave-every",
        type=int,
        default=0,
        help="Automatically save every N frames. Use 0 to save only when S is pressed.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    class_names = load_class_names(args.classes)
    device = get_device()
    model = load_trained_model(args.model, class_names, device)
    hands_detector = create_handpose_detector() if args.preprocess == "handpose" else None
    save_dir = Path(args.save_dir)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {args.camera}. Try --camera 1.")

    prediction = "..."
    confidence = 0.0
    top3: list[tuple[str, float]] = []
    frame_count = 0

    print("Camera started. Put one hand inside the green box.")
    print("Press S to save the current model input frame.")
    print("Press Q in the camera window to quit.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        height, width = frame.shape[:2]
        size = min(args.roi_size, width, height)
        x1 = (width - size) // 2
        y1 = (height - size) // 2
        x2 = x1 + size
        y2 = y1 + size
        roi_frame = frame[y1:y2, x1:x2]
        model_frame = prepare_model_input(roi_frame, args.preprocess, hands_detector)

        if frame_count % max(args.skip_frames, 1) == 0:
            prediction, confidence, top3 = predict_frame(model_frame, model, class_names, device)
        if args.autosave_every > 0 and frame_count % args.autosave_every == 0:
            saved_path = save_frame(save_dir, model_frame, prediction, confidence)
            print(f"Saved: {saved_path}")

        draw_overlay(frame, (x1, y1, x2, y2), prediction, confidence, top3)
        cv2.imshow("ASL Camera Test", frame)
        if not args.hide_processed:
            cv2.imshow("Model Input 400x400", model_frame)

        frame_count += 1
        key = cv2.waitKey(1) & 0xFF
        if key == ord("s"):
            saved_path = save_frame(save_dir, model_frame, prediction, confidence)
            print(f"Saved: {saved_path}")
        elif key == ord("q"):
            break

    cap.release()
    if hands_detector is not None:
        hands_detector.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
