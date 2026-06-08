'''
Clip-based Dataset for video-level temporal training.

Loads T sequential frames from the same source video,
identified via the video→frame mapping built from preprocessing.
'''
import json
import random
from pathlib import Path
from typing import List, Tuple, Optional

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class VideoClipDataset(Dataset):
    '''Video-level clip dataset for temporal detection.

    Each sample is a clip of T sequential frames from the same video.

    Args:
        data_root: Root directory containing real/ and fake/ face frame dirs
        mapping_path: video_frames.json mapping file
        split: 'train' or 'val'
        frames_per_clip: number of frames per clip (default 8)
        input_size: (H, W) for face crops
        val_videos_per_class: number of videos to reserve for validation
        seed: random seed for video-level split
    '''

    def __init__(
        self,
        data_root: str,
        mapping_path: str,
        split: str = 'train',
        frames_per_clip: int = 8,
        input_size: Tuple[int, int] = (224, 224),
        val_videos_per_class: int = 30,
        seed: int = 42,
    ):
        self.data_root = Path(data_root)
        self.frames_per_clip = frames_per_clip
        self.input_size = input_size
        self.split = split

        # Load mapping
        with open(mapping_path, 'r') as f:
            mapping = json.load(f)

        # Enumerate actual frame files
        real_files = sorted(
            str(p) for p in (self.data_root / 'real').glob('*.jpg')
        )
        fake_files = sorted(
            str(p) for p in (self.data_root / 'fake').glob('*.jpg')
        )

        # Build video→frame list
        real_videos = []
        for v in mapping['real']:
            if v['count'] >= frames_per_clip:
                real_videos.append(real_files[v['start']:v['start'] + v['count']])

        fake_videos = []
        for v in mapping['fake']:
            if v['count'] >= frames_per_clip:
                fake_videos.append(fake_files[v['start']:v['start'] + v['count']])

        # Video-level train/val split
        rng = random.Random(seed)
        rng.shuffle(real_videos)
        rng.shuffle(fake_videos)

        if split == 'train':
            self.real_videos = real_videos[val_videos_per_class:]
            self.fake_videos = fake_videos[val_videos_per_class:]
        else:
            self.real_videos = real_videos[:val_videos_per_class]
            self.fake_videos = fake_videos[:val_videos_per_class]

        # Flatten: each sample is one clip from one video
        # For training: one random clip per video per epoch
        # For validation: one centered clip per video
        self.video_list = (
            [(v, 0) for v in self.real_videos] +
            [(v, 1) for v in self.fake_videos]
        )

        # ImageNet normalization
        self.register_mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.register_std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    def __len__(self):
        return len(self.video_list)

    def __getitem__(self, idx):
        frames_paths, label = self.video_list[idx]
        n_frames = len(frames_paths)

        if self.split == 'train':
            # Random start position
            max_start = n_frames - self.frames_per_clip
            start = random.randint(0, max_start)
        else:
            # Centered clip
            start = (n_frames - self.frames_per_clip) // 2

        clip = []
        for i in range(start, start + self.frames_per_clip):
            img = cv2.imread(frames_paths[i])
            if img is None:
                # Fallback: duplicate last valid frame
                if clip:
                    img = clip[-1]
                else:
                    img = np.zeros((*self.input_size, 3), dtype=np.uint8)
            else:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, (self.input_size[1], self.input_size[0]))
            clip.append(img)

        # Stack to (T, H, W, C) → (T, C, H, W)
        clip = np.stack(clip, axis=0)  # (T, H, W, C)
        clip = torch.from_numpy(clip).permute(0, 3, 1, 2).float() / 255.0  # (T, C, H, W)

        # Normalize
        clip = (clip - self.register_mean) / self.register_std

        label_tensor = torch.tensor(label, dtype=torch.long)
        return clip, label_tensor


def create_temporal_dataloaders(
    data_root: str,
    mapping_path: str,
    batch_size: int = 8,
    frames_per_clip: int = 8,
    input_size: Tuple[int, int] = (224, 224),
    num_workers: int = 2,
    val_videos_per_class: int = 30,
    seed: int = 42,
):
    '''Create train/val DataLoaders for temporal training.'''
    from torch.utils.data import DataLoader

    train_set = VideoClipDataset(
        data_root=data_root,
        mapping_path=mapping_path,
        split='train',
        frames_per_clip=frames_per_clip,
        input_size=input_size,
        val_videos_per_class=val_videos_per_class,
        seed=seed,
    )
    val_set = VideoClipDataset(
        data_root=data_root,
        mapping_path=mapping_path,
        split='val',
        frames_per_clip=frames_per_clip,
        input_size=input_size,
        val_videos_per_class=val_videos_per_class,
        seed=seed,
    )

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_set, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )

    return train_loader, val_loader
