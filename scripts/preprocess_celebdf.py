"""Preprocess Celeb-DF v2 subset for cross-domain evaluation."""

import sys, os, random, cv2, numpy as np
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, ".")

# Face detector (same as preprocess_all.py)
cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
detector = cv2.CascadeClassifier(cascade_path)

def extract_faces(video_path, n_frames=10, input_size=224):
    """Extract face ROIs from a video."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= n_frames:
        indices = list(range(total))
    else:
        step = max(1, total // n_frames)
        indices = list(range(0, total, step))[:n_frames]

    faces = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        dets = detector.detectMultiScale(gray, 1.1, 5, minSize=(60,60))
        if len(dets) == 0:
            continue
        x,y,w,h = max(dets, key=lambda r: r[2]*r[3])
        # margin
        mx, my = int(w*0.2), int(h*0.2)
        x1 = max(0, x-mx); y1 = max(0, y-my)
        x2 = min(frame.shape[1], x+w+mx); y2 = min(frame.shape[0], y+h+my)
        face = frame[y1:y2, x1:x2]
        if face.size == 0:
            continue
        face = cv2.resize(face, (input_size, input_size))
        faces.append(face)
    cap.release()
    return faces

random.seed(42)
data_root = Path("data/raw/Celeb-DF_v2")
out_root = Path("data/processed/celeb_df")
out_root.mkdir(parents=True, exist_ok=True)
(out_root / "real").mkdir(exist_ok=True)
(out_root / "fake").mkdir(exist_ok=True)

# Sample videos
real_vids = list((data_root / "YouTube-real").glob("*.mp4"))
fake_vids = list((data_root / "Celeb-synthesis").glob("*.mp4"))

n_real = min(100, len(real_vids))
n_fake = min(100, len(fake_vids))

real_sample = random.sample(real_vids, n_real)
fake_sample = random.sample(fake_vids, n_fake)

print(f"Processing {n_real} real + {n_fake} fake videos...")

img_idx = 0
total_faces = 0

for label, vids in [(0, real_sample), (1, fake_sample)]:
    subdir = "real" if label == 0 else "fake"
    for vp in tqdm(vids, desc=subdir):
        faces = extract_faces(vp, n_frames=10)
        for face in faces:
            path = str(out_root / subdir / f"{img_idx:06d}.jpg")
            cv2.imwrite(path, face)
            img_idx += 1
            total_faces += 1

print(f"\nTotal faces extracted: {total_faces}")
print(f"Output: {out_root}")
