"""监督模型特征提取器。

使用 Week 1 训练的 MobileNetV3 监督模型提取深度特征，
用于无监督流水线中的初始伪标签生成 (方案 A)。

与 DCTFeatureExtractor 形成互补:
- DCT: 纯无监督, 物理先验, 适合 C0 无损数据
- ModelFeatureExtractor: 半监督, 深度特征, 适合 C23 压缩数据
"""
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
from torch import nn


class ModelFeatureExtractor(nn.Module):
    """基于预训练监督模型的深度特征提取器。

    Args:
        checkpoint_path: Week 1 训练的 .pt 文件路径
        device: 计算设备
        input_size: 输入图像尺寸 (H, W)
    """

    def __init__(
        self,
        checkpoint_path: str = "checkpoints/best.pt",
        device: str = "cuda",
        input_size: Tuple[int, int] = (224, 224),
    ):
        super().__init__()
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.input_size = input_size

        # 延迟加载模型 (节省显存)
        self.checkpoint_path = Path(checkpoint_path)
        self._model: Optional[nn.Module] = None

        # ImageNet 归一化参数 (与训练时一致)
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def _load_model(self) -> nn.Module:
        """延迟加载模型 (首次调用时)。"""
        if self._model is not None:
            return self._model

        from src.models import create_model

        self._model = create_model(
            {"pretrained": True, "num_classes": 2}, self.device
        )

        if self.checkpoint_path.exists():
            ckpt = torch.load(
                str(self.checkpoint_path), map_location=self.device, weights_only=True
            )
            self._model.load_state_dict(ckpt["model_state_dict"])
            self._model.eval()

        return self._model

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        model = self._load_model()
        x = x.to(self.device)
        x = (x - self.mean.to(self.device)) / self.std.to(self.device)
        return model.extract_features(x)
    def extract_numpy(self, images: np.ndarray, batch_size: int = 64) -> np.ndarray:
        """从 NumPy 图像数组提取特征。

        Args:
            images: (N, H, W, C) uint8 [0, 255] 或 float32 [0, 1]
            batch_size: GPU 批次大小

        Returns:
            (N, 576) float32 特征矩阵
        """
        if images.dtype == np.uint8:
            images = images.astype(np.float32) / 255.0

        # (N, H, W, C) -> (N, C, H, W)
        if images.ndim == 3:
            images = images[None, ...]
        if images.shape[-1] in (1, 3):
            images = np.transpose(images, (0, 3, 1, 2))

        all_feats = []
        for i in range(0, len(images), batch_size):
            batch = torch.from_numpy(images[i:i + batch_size])
            feats = self.forward(batch).cpu().numpy()
            all_feats.append(feats)

        return np.concatenate(all_feats, axis=0)

    def extract_from_directory(
        self,
        data_root: str,
        max_per_class: Optional[int] = None,
        batch_size: int = 64,
    ) -> Tuple[np.ndarray, np.ndarray, list]:
        """从预处理目录提取所有图像的特征。

        Returns:
            features: (N, 576) 特征矩阵
            labels: (N,) 真值标签 (仅用于评估)
            paths: (N,) 文件路径列表
        """
        import cv2

        data_root = Path(data_root)
        real_dir = data_root / "real"
        fake_dir = data_root / "fake"

        all_paths = []
        all_labels = []

        for label, d in [(0, real_dir), (1, fake_dir)]:
            files = sorted(d.glob("*.jpg"))
            if max_per_class:
                files = files[:max_per_class]
            for f in files:
                all_paths.append(str(f))
                all_labels.append(label)

        features = []
        batch_imgs = []

        for path, label in zip(all_paths, all_labels):
            img = cv2.imread(path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            img = np.transpose(img, (2, 0, 1))
            batch_imgs.append(img)

            if len(batch_imgs) >= batch_size:
                stacked = np.stack(batch_imgs)
                features.append(self.extract_numpy(stacked))
                batch_imgs = []

        if batch_imgs:
            stacked = np.stack(batch_imgs)
            features.append(self.extract_numpy(stacked))

        all_features = np.concatenate(features, axis=0)
        return all_features, np.array(all_labels), all_paths
