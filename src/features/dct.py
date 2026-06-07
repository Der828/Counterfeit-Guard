"""DCT 频域特征提取器。

对单帧/批量人脸 ROI 进行 8x8 块 DCT 变换，提取高频残差特征。
用于无监督训练的物理先验信号 —— Phase 2 Week 2-3。

配置 (来自 unsupervised.yaml pseudo_label.dct):
    block_size: 8         - DCT 块尺寸
    num_components: 64    - 每块系数数 (8x8=64)
    high_freq_ratio: 0.5  - 高频保留比例
    norm: "log_scale"     - log 归一化
"""
import math
from typing import Optional, Tuple

import numpy as np
import torch
from torch import nn


def zigzag_indices(block_size: int) -> np.ndarray:
    """生成 zigzag 扫描顺序索引，用于按频率排序 DCT 系数。

    返回形状 (block_size * block_size,) 的索引数组，
    索引 0 为 DC 分量，索引 63 为最高频分量。
    """
    rows, cols = block_size, block_size
    indices = np.zeros(rows * cols, dtype=int)
    i, j = 0, 0
    up = True
    for k in range(rows * cols):
        indices[k] = i * cols + j
        if up:
            if j == cols - 1:
                i += 1
                up = False
            elif i == 0:
                j += 1
                up = False
            else:
                i -= 1
                j += 1
        else:
            if i == rows - 1:
                j += 1
                up = True
            elif j == 0:
                i += 1
                up = True
            else:
                i += 1
                j -= 1
    return indices


class DCTFeatureExtractor(nn.Module):
    """基于块 DCT 的频域特征提取器。

    Args:
        block_size: DCT 块大小 (默认 8)
        high_freq_ratio: 高频系数保留比例 (默认 0.5)
        norm: 归一化方式, "log_scale" 或 "l2"
        input_size: 输入图像尺寸 (H, W)
    """

    def __init__(
        self,
        block_size: int = 8,
        high_freq_ratio: float = 0.5,
        norm: str = "log_scale",
        input_size: Tuple[int, int] = (224, 224),
    ):
        super().__init__()
        self.block_size = block_size
        self.high_freq_ratio = high_freq_ratio
        self.norm = norm
        self.input_size = input_size

        # 预计算 zigzag 索引
        self.register_buffer(
            "zigzag_idx", torch.tensor(zigzag_indices(block_size), dtype=torch.long)
        )

        # 每块的系数总数
        total_coeffs = block_size * block_size
        # 高频系数数量
        low_freq_keep = int(total_coeffs * (1 - high_freq_ratio))
        self.num_features = total_coeffs - low_freq_keep  # 输出特征维度

        # 预计算 DCT 基函数 (block_size x block_size)
        self.register_buffer("dct_basis", self._build_dct_basis())

        # 网格坐标
        h_blocks = input_size[0] // block_size
        w_blocks = input_size[1] // block_size
        self.num_blocks = h_blocks * w_blocks
        self.h_blocks = h_blocks
        self.w_blocks = w_blocks

    def _build_dct_basis(self) -> torch.Tensor:
        """构建 2D DCT 基函数矩阵 (block_size, block_size, block_size*block_size)。"""
        N = self.block_size
        basis = torch.zeros(N, N, N * N)
        for u in range(N):
            for v in range(N):
                cu = 1.0 / math.sqrt(2) if u == 0 else 1.0
                cv = 1.0 / math.sqrt(2) if v == 0 else 1.0
                for x in range(N):
                    for y in range(N):
                        basis[x, y, u * N + v] = (
                            cu * cv
                            * math.cos((2 * x + 1) * u * math.pi / (2 * N))
                            * math.cos((2 * y + 1) * v * math.pi / (2 * N))
                        )
        # 除以 N 做归一化 (与 scipy.fftpack.dct 兼容)
        basis = basis * (2.0 / N)
        return basis.reshape(N * N, N, N)  # (64, 8, 8)

    def _block_dct_2d(self, blocks: torch.Tensor) -> torch.Tensor:
        """对图像块执行 2D DCT 变换。

        Args:
            blocks: (B, C, N_blocks, block_size, block_size)

        Returns:
            DCT 系数: (B, C, N_blocks, total_coeffs)
        """
        B, C, Nb, H, W = blocks.shape
        # 展开为 (B*C*Nb, block_size, block_size)
        blocks_flat = blocks.reshape(-1, H, W)
        # DCT: coeffs = basis @ blocks @ basis^T
        coeffs = torch.einsum("kij,bij->bk", self.dct_basis, blocks_flat)
        # 按 zigzag 排序: (B*C*Nb, total_coeffs)
        coeffs_sorted = coeffs[:, self.zigzag_idx]
        return coeffs_sorted.reshape(B, C, Nb, -1)

    def forward(self, x: torch.Tensor, return_full: bool = False) -> torch.Tensor:
        """提取 DCT 频域特征。

        Args:
            x: (B, C, H, W) 输入图像，值域 [0, 1]
            return_full: 是否返回全系数 (用于可视化)

        Returns:
            (B, num_blocks * num_features) 高频 DCT 特征向量
        """
        B, C, H, W = x.shape
        assert H % self.block_size == 0 and W % self.block_size == 0, (
            f"输入尺寸 {H}x{W} 必须被 block_size={self.block_size} 整除"
        )

        # 提取块: (B, C, H, W) -> (B, C, h_blocks, w_blocks, block_size, block_size)
        hb = H // self.block_size
        wb = W // self.block_size
        blocks = x.unfold(2, self.block_size, self.block_size).unfold(
            3, self.block_size, self.block_size
        )  # (B, C, hb, wb, block_size, block_size)

        # 重排: (B, C, hb*wb, block_size, block_size)
        blocks = blocks.permute(0, 1, 2, 3, 4, 5).reshape(B, C, hb * wb, self.block_size, self.block_size)

        # 2D DCT per block
        dct_coeffs = self._block_dct_2d(blocks)  # (B, C, num_blocks, total_coeffs)

        if return_full:
            return dct_coeffs

        # 取高频分量 (zigzag 后半部分)
        total_coeffs = self.block_size * self.block_size
        low_freq_keep = int(total_coeffs * (1 - self.high_freq_ratio))
        high_freq = dct_coeffs[:, :, :, low_freq_keep:]  # (B, C, num_blocks, num_features)

        # 取幅度 (abs)
        high_freq = high_freq.abs()

        # 按块平均 -> (B, C, num_features)
        high_freq = high_freq.mean(dim=2)

        # 归一化
        if self.norm == "log_scale":
            high_freq = torch.log1p(high_freq)
        elif self.norm == "l2":
            high_freq = high_freq / (high_freq.norm(dim=-1, keepdim=True) + 1e-8)

        return high_freq.reshape(B, -1)  # (B, C * num_features)

    @torch.no_grad()
    def extract_numpy(self, images: np.ndarray) -> np.ndarray:
        """从 NumPy 图像数组提取特征。

        Args:
            images: (N, H, W, C) uint8 [0, 255] 或 (N, H, W) 灰度

        Returns:
            (N, feature_dim) float32 特征矩阵
        """
        if images.ndim == 3:
            images = images[..., None]  # (N, H, W) -> (N, H, W, 1)
        if images.shape[-1] == 1:
            images = np.repeat(images, 3, axis=-1)

        # 转到 (N, C, H, W) float32 [0, 1]
        x = torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255.0
        return self.forward(x).cpu().numpy()


def create_dct_extractor(config: dict) -> DCTFeatureExtractor:
    """工厂函数：根据配置创建 DCT 特征提取器。"""
    dct_cfg = config.get("pseudo_label", {}).get("dct", {})
    return DCTFeatureExtractor(
        block_size=dct_cfg.get("block_size", 8),
        high_freq_ratio=dct_cfg.get("high_freq_ratio", 0.5),
        norm=dct_cfg.get("norm", "log_scale"),
    )
