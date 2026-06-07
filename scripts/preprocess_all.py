"""
Video preprocessing: face detection, alignment, ROI extraction.

Uses OpenCV DNN face detector (YuNet) - no model download needed.
Falls back to Haar cascade if needed.
"""
import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import List, Tuple, Optional

import cv2
import numpy as np
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def parse_args():
    parser = argparse.ArgumentParser(description="FF++ video preprocessing")
    parser.add_argument("--data_root", type=str,
                        default="data/raw/FaceForensics++_C23")
    parser.add_argument("--output_dir", type=str, default="data/processed")
    parser.add_argument("--num_original", type=int, default=200)
    parser.add_argument("--num_fake_per_method", type=int, default=50)
    parser.add_argument("--frames_per_video", type=int, default=20)
    parser.add_argument("--input_size", type=int, default=224)
    parser.add_argument("--margin_ratio", type=float, default=0.2)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--methods", type=str, nargs="+",
                        default=["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"])
    return parser.parse_args()


class FaceDetector:
    """Face detector using OpenCV built-in models.

    Attempts YuNet (DNN) first, falls back to Haar cascade.
    """

    def __init__(self):
        self.backend = "haar"  # default
        self._init_detector()

    def _init_detector(self):
        """Try to initialize the best available detector."""
        # Try YuNet DNN model (ships with OpenCV contrib or can be downloaded)
        yunet_path = Path(cv2.data.haarcascades).parent / "yunet" / "face_detection_yunet_2023mar.onnx"
        if yunet_path.exists():
            try:
                self.dnn = cv2.FaceDetectorYN.create(
                    str(yunet_path), "", (320, 320), 0.6, 0.3, 5000
                )
                self.backend = "yunet"
                print("Face detector: YuNet (OpenCV DNN)")
                return
            except Exception:
                pass

        # Fallback: Haar cascade (always available)
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.haar = cv2.CascadeClassifier(cascade_path)
        self.backend = "haar"
        print("Face detector: Haar Cascade (built-in)")

    def detect(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detect faces, return list of (x1, y1, x2, y2) bboxes."""
        if self.backend == "yunet":
            h, w = frame.shape[:2]
            self.dnn.setInputSize((w, h))
            _, faces = self.dnn.detect(frame)
            if faces is None or len(faces) == 0:
                return []
            # YuNet returns [x, y, w, h, ...] for each face
            return [(int(f[0]), int(f[1]), int(f[0]+f[2]), int(f[1]+f[3]))
                    for f in faces]

        # Haar cascade
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.haar.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5,
            minSize=(60, 60), flags=cv2.CASCADE_SCALE_IMAGE
        )
        if len(faces) == 0:
            return []
        # Return largest face
        largest = max(faces, key=lambda r: r[2] * r[3])
        x, y, w, h = largest
        return [(x, y, x + w, y + h)]


def extract_face_roi(
    frame: np.ndarray,
    bbox: Tuple[int, int, int, int],
    input_size: int = 224,
    margin_ratio: float = 0.2,
) -> Optional[np.ndarray]:
    """Extract and resize face ROI."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox

    bw, bh = x2 - x1, y2 - y1
    mx = int(bw * margin_ratio)
    my = int(bh * margin_ratio)
    x1 = max(0, x1 - mx)
    y1 = max(0, y1 - my)
    x2 = min(w, x2 + mx)
    y2 = min(h, y2 + my)

    if x2 <= x1 or y2 <= y1:
        return cv2.resize(frame, (input_size, input_size))

    face = frame[y1:y2, x1:x2]
    return cv2.resize(face, (input_size, input_size))


def process_video(
    video_path: str,
    detector: FaceDetector,
    input_size: int,
    margin_ratio: float,
    frames_per_video: int,
) -> List[np.ndarray]:
    """Extract face ROIs from a video."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= frames_per_video:
        sample_indices = list(range(total_frames))
    else:
        step = max(1, total_frames // frames_per_video)
        sample_indices = list(range(0, total_frames, step))[:frames_per_video]

    faces = []
    for idx in sample_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue

        detections = detector.detect(frame)
        if not detections:
            continue

        face = extract_face_roi(frame, detections[0], input_size, margin_ratio)
        if face is not None:
            faces.append(face)

    cap.release()
    return faces


def create_split(samples: List[Tuple[str, int]], val_ratio: float, seed: int) -> dict:
    """Create train/val split as JSON."""
    random.seed(seed)
    indices = list(range(len(samples)))
    random.shuffle(indices)

    n_val = int(len(indices) * val_ratio)
    val_idx = set(indices[:n_val])
    train_idx = set(indices[n_val:])

    train_data = {"real": [], "fake": []}
    val_data = {"real": [], "fake": []}

    for i, (path, label) in enumerate(samples):
        target = val_data if i in val_idx else train_data
        if label == 0:
            target["real"].append(path)
        else:
            target["fake"].append(path)

    return {"train": train_data, "val": val_data}


def main():
    args = parse_args()
    random.seed(args.seed)

    data_root = Path(args.data_root)
    output_dir = Path(args.output_dir)
    real_dir = output_dir / "real"
    fake_dir = output_dir / "fake"
    real_dir.mkdir(parents=True, exist_ok=True)
    fake_dir.mkdir(parents=True, exist_ok=True)

    detector = FaceDetector()

    samples = []
    img_idx = 0
    total_faces = 0
    total_skipped = 0

    # --- Original (real) videos ---
    original_dir = data_root / "original"
    orig_videos = sorted(original_dir.glob("*.mp4"))[:args.num_original]
    print(f"\nProcessing {len(orig_videos)} original videos...")

    for video_path in tqdm(orig_videos, desc="Real"):
        faces = process_video(
            str(video_path), detector,
            args.input_size, args.margin_ratio, args.frames_per_video
        )
        for face in faces:
            save_path = str(real_dir / f"{img_idx:06d}.jpg")
            cv2.imwrite(save_path, face)
            samples.append((save_path, 0))
            img_idx += 1
            total_faces += 1

    # --- Manipulated (fake) videos ---
    for method in args.methods:
        method_dir = data_root / method
        if not method_dir.exists():
            print(f"  Skipping {method}: not found")
            continue

        fake_videos = sorted(method_dir.glob("*.mp4"))[:args.num_fake_per_method]
        print(f"\nProcessing {len(fake_videos)} {method} videos...")

        for video_path in tqdm(fake_videos, desc=method):
            faces = process_video(
                str(video_path), detector,
                args.input_size, args.margin_ratio, args.frames_per_video
            )
            for face in faces:
                save_path = str(fake_dir / f"{img_idx:06d}.jpg")
                cv2.imwrite(save_path, face)
                samples.append((save_path, 1))
                img_idx += 1
                total_faces += 1

    # --- Create split ---
    split = create_split(samples, args.val_ratio, args.seed)
    splits_dir = Path("data/splits")
    splits_dir.mkdir(parents=True, exist_ok=True)

    with open(splits_dir / "train.json", "w") as f:
        json.dump(split["train"], f)
    with open(splits_dir / "val.json", "w") as f:
        json.dump(split["val"], f)

    # --- Summary ---
    n_real = sum(1 for _, l in samples if l == 0)
    n_fake = sum(1 for _, l in samples if l == 1)
    print(f"\n{'='*55}")
    print(f"Preprocessing complete.")
    print(f"  Detector:      {detector.backend}")
    print(f"  Real faces:    {n_real}")
    print(f"  Fake faces:    {n_fake}")
    print(f"  Total faces:   {n_real + n_fake}")
    print(f"  Train:         {len(split['train']['real'])} real + {len(split['train']['fake'])} fake")
    print(f"  Val:           {len(split['val']['real'])} real + {len(split['val']['fake'])} fake")
    print(f"  Output:        {output_dir.resolve()}")
    print(f"  Splits:        {splits_dir.resolve()}")
    print(f"{'='*55}")


if __name__ == "__main__":
    main()
