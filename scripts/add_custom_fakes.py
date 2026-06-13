"""
将自定义 AI 假视频加入训练集 — 一键脚本。

用法: python scripts/add_custom_fakes.py --input <视频目录>

流程: 人脸提取 → 保存帧 → 更新 train.json / val.json
"""
import argparse, json, sys
from pathlib import Path
from typing import List, Tuple
import cv2, numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.preprocess_all import FaceDetector, extract_face_roi, process_video


def parse_args():
    p = argparse.ArgumentParser(description="Add custom AI fake videos to training set")
    p.add_argument("--input", required=True, help="Directory containing fake MP4 videos")
    p.add_argument("--frames_per_video", type=int, default=20)
    p.add_argument("--input_size", type=int, default=224)
    p.add_argument("--val_ratio", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    input_dir = Path(args.input)
    if not input_dir.exists():
        print(f"ERROR: {input_dir} not found")
        sys.exit(1)

    data_processed = PROJECT_ROOT / "data" / "processed"
    fake_dir = data_processed / "fake"
    fake_dir.mkdir(parents=True, exist_ok=True)

    # Find next available image index
    existing = list(fake_dir.glob("*.jpg"))
    max_idx = max([int(f.stem) for f in existing]) if existing else 0
    next_idx = max_idx + 1
    print(f"Existing fake frames: {len(existing)}, starting at index {next_idx:06d}")

    # Detect videos
    videos = sorted(input_dir.glob("*"))
    videos = [v for v in videos if v.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv", ".webm"}]
    print(f"Found {len(videos)} videos")

    detector = FaceDetector()
    new_samples = []
    total_faces = 0

    for i, video_path in enumerate(videos):
        if i % 20 == 0:
            print(f"  Processing {i+1}/{len(videos)}...")
        try:
            faces = process_video(
                str(video_path), detector, args.input_size, 0.2, args.frames_per_video
            )
        except Exception as e:
            print(f"  SKIP {video_path.name}: {e}")
            continue

        for face in faces:
            save_path = str(fake_dir / f"{next_idx:06d}.jpg")
            cv2.imwrite(save_path, face)
            new_samples.append((save_path, 1))  # label=1 (fake)
            next_idx += 1
            total_faces += 1

    print(f"\nExtracted {total_faces} face frames from {len(videos)} videos")

    if total_faces == 0:
        print("No faces extracted, aborting.")
        sys.exit(1)

    # Load existing splits
    import random
    random.seed(args.seed)
    splits_dir = PROJECT_ROOT / "data" / "splits"

    for split_name in ["train.json", "val.json"]:
        split_path = splits_dir / split_name
        with open(split_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        print(f"  {split_name}: before = {len(data['real'])} real + {len(data['fake'])} fake")

    # Add new samples to train/val split
    indices = list(range(len(new_samples)))
    random.shuffle(indices)
    n_val = max(1, int(len(indices) * args.val_ratio))
    val_idx = set(indices[:n_val])

    for split_name in ["train.json", "val.json"]:
        split_path = splits_dir / split_name
        with open(split_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        for i, (path, label) in enumerate(new_samples):
            is_val = i in val_idx
            if (split_name == "val.json" and is_val) or (split_name == "train.json" and not is_val):
                data["fake"].append(path)

        with open(split_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        print(f"  {split_name}: after = {len(data['real'])} real + {len(data['fake'])} fake")

    print(f"\nDone. {total_faces} new fake frames added from seedance videos.")
    print(f"Next: python scripts/train_supervised.py --config configs/training/supervised_baseline.yaml")


if __name__ == "__main__":
    main()
