"""
数据加载模块 — PyTorch Dataset

支持单帧（图像级）和多帧序列（视频级）两种加载模式。
v2: 新增 fake_sbi/fake_fsbi 目录扫描 + 压缩增强 per-label 控制。
"""
import json
from pathlib import Path
from typing import Optional, Tuple, List

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class DeepfakeDataset(Dataset):
    """深度伪造检测数据集。

    目录结构约定 (v2):
        root/
          real/           # 真实人脸帧
          fake/           # FF++ 伪造人脸帧
          fake_sbi/       # SBI 生成伪造帧 (标签=1)
          fake_fsbi/      # FSBI/DWT 增强伪造帧 (标签=1)

    Args:
        root: 预处理后人脸 ROI 的根目录
        split_file: 数据集划分 JSON 文件路径
        val_split_file: 验证集划分 JSON 文件路径
        mode: "train" | "val" | "test"
        input_size: 模型输入尺寸 (H, W)
        is_train: 是否应用训练增强
        use_compression: 是否对 fake 样本施加压缩退化增强
        frames_per_clip: >1 时加载多帧序列（视频级）
        frame_stride: 多帧采样间隔
    """

    def __init__(
        self,
        root: str,
        split_file: Optional[str] = None,
        val_split_file: Optional[str] = None,
        mode: str = "train",
        input_size: Tuple[int, int] = (224, 224),
        is_train: bool = True,
        use_compression: bool = False,
        frames_per_clip: int = 1,
        frame_stride: int = 1,
    ):
        self.root = Path(root)
        self.mode = mode
        self.input_size = input_size
        self.is_train = is_train
        self.use_compression = use_compression
        self.frames_per_clip = frames_per_clip
        self.frame_stride = frame_stride

        self.samples: List[Tuple[str, int]] = []  # (path, label) — 0=real, 1=fake

        # 验证集优先使用 val_split_file
        if mode == "val" and val_split_file and Path(val_split_file).exists():
            self._load_split(val_split_file)
        elif split_file and Path(split_file).exists():
            self._load_split(split_file)
        else:
            self._scan_directory()

    def _load_split(self, split_file: str) -> None:
        """从 JSON 划分文件加载样本列表。

        JSON 格式:
            {"real": ["path/to/img1.jpg", ...], "fake": ["path/to/img2.jpg", ...]}
        支持 fake 路径来自 fake_sbi/ 或 fake_fsbi/ 子目录（由外部脚本生成划分时指定）。
        """
        with open(split_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        for path in data.get("real", []):
            self.samples.append((path, 0))
        for path in data.get("fake", []):
            self.samples.append((path, 1))

    def _scan_directory(self) -> None:
        """自动扫描目录结构。

        扫描顺序: real/ → fake/ → fake_sbi/ → fake_fsbi/
        所有 fake 子目录标记为 label=1。
        """
        _IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

        # real (label=0)
        real_dir = self.root / "real"
        if real_dir.exists():
            for p in sorted(real_dir.glob("*")):
                if p.suffix.lower() in _IMG_EXTS:
                    self.samples.append((str(p), 0))

        # fake subdirectories (label=1)
        for subdir_name in ["fake", "fake_sbi", "fake_fsbi"]:
            subdir = self.root / subdir_name
            if subdir.exists():
                for p in sorted(subdir.glob("*")):
                    if p.suffix.lower() in _IMG_EXTS:
                        self.samples.append((str(p), 1))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        path, label = self.samples[idx]
        image = self._load_image(path)

        # 训练时应用数据增强
        if self.is_train:
            from .augmentations import apply_train_augmentation

            # 压缩增强仅作用于 fake 样本 (label=1)
            do_compress = self.use_compression and label == 1
            image = apply_train_augmentation(
                image, self.input_size, use_compression=do_compress
            )

        # 转换为 tensor: (C, H, W), float32, [0, 1]
        if isinstance(image, np.ndarray):
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        else:
            image = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0

        # ImageNet 标准化
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        image = (image - mean) / std

        label_tensor = torch.tensor(label, dtype=torch.long)
        return image, label_tensor

    def _load_image(self, path: str):
        """加载并预处理单张图像（支持中文路径）。"""
        # 中文路径安全读取: np.fromfile + cv2.imdecode
        img_array = np.fromfile(path, dtype=np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"无法读取图像: {path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.input_size[1], self.input_size[0]))
        return img


def create_dataloaders(
    root: str,
    split_file: Optional[str] = None,
    val_split_file: Optional[str] = None,
    batch_size: int = 16,
    input_size: Tuple[int, int] = (224, 224),
    num_workers: int = 4,
    use_compression: bool = False,
    frames_per_clip: int = 1,
):
    """便捷工厂函数：创建 train/val DataLoader。

    Args:
        use_compression: 训练集是否启用压缩增强（仅对 fake 样本）
    """
    from torch.utils.data import DataLoader

    train_set = DeepfakeDataset(
        root=root, split_file=split_file, val_split_file=val_split_file,
        mode="train", input_size=input_size, is_train=True,
        use_compression=use_compression, frames_per_clip=frames_per_clip,
    )
    val_set = DeepfakeDataset(
        root=root, split_file=split_file, val_split_file=val_split_file,
        mode="val", input_size=input_size, is_train=False,
        frames_per_clip=frames_per_clip,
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
