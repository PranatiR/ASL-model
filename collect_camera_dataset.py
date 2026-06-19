import argparse
from datetime import datetime
from pathlib import Path

import cv2

from camera_test import DATASET_IMAGE_SIZE, create_handpose_detector, prepare_model_input


def save_image(output_dir: Path, label: str, image, count: int) -> Path:
    label_dir = output_dir / label.lower()
    label_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = label_dir / f"{label.lower()}_{timestamp}_{count:05d}.jpg"
    cv2.imwrite(str(path), image)
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect camera images for ASL retraining.")
    parser.add_argument("label", help="Class label to collect, for example: a, b, c, 0, 1.")
    parser.add_argument("--output", default="camera_dataset", help="Dataset folder to save into.")
    parser.add_argument("--camera", type=int, default=0, help="Camera index. Try 1 if 0 does not work.")
    parser.add_argument("--roi-size", type=int, default=320, help="Size of the square hand region.")
    parser.add_argument(
        "--preprocess",
        choices=("handpose", "black", "raw"),
        default="handpose",
        help="Preprocessing used before saving.",
    )
    parser.add_argument(
        "--autosave-every",
        type=int,
        default=0,
        help="Automatically save every N frames. Use 0 to save only when S is pressed.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output)
    hands_detector = create_handpose_detector() if args.preprocess == "handpose" else None

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {args.camera}. Try --camera 1.")

    frame_count = 0
    saved_count = 0

    print(f"Collecting label: {args.label}")
    print(f"Saving {DATASET_IMAGE_SIZE}x{DATASET_IMAGE_SIZE} images to: {output_dir / args.label.lower()}")
    print("Press S to save one image. Press Q to quit.")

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

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 105), (0, 0, 0), -1)
        cv2.putText(
            frame,
            f"Collecting: {args.label.upper()}   Saved: {saved_count}",
            (20, 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            "Hold the sign inside the box. Press S to save, Q to quit.",
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        if args.autosave_every > 0 and frame_count % args.autosave_every == 0:
            saved_count += 1
            path = save_image(output_dir, args.label, model_frame, saved_count)
            print(f"Saved: {path}")

        cv2.imshow("Collect ASL Dataset", frame)
        cv2.imshow("Saved Image Preview", model_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("s"):
            saved_count += 1
            path = save_image(output_dir, args.label, model_frame, saved_count)
            print(f"Saved: {path}")
        elif key == ord("q"):
            break

        frame_count += 1

    cap.release()
    if hands_detector is not None:
        hands_detector.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
