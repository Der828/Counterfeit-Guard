"""
时序检测模块 —— 视频级深度伪造检测。

在 MobileNetV3-Small 骨干之上加入浅层 LSTM，
对 8 帧 clip 提取时序一致性特征后分类。

架构:
    clip (B, T=8, C, H, W)
      -> MobileNetV3 逐帧提取 576-dim 特征 (共享权重)
      -> 1-layer LSTM (576 -> 128 hidden)
      -> 取最后时刻 hidden state
      -> Linear(128, 2) 分类

VRAM 预算 (8帧, batch=8, FP16):
    Backbone (shared): ~3.5 GB
    LSTM activations: ~1.5 GB
    总计: ~5 GB, 在 8GB 内安全
"""
import torch
import torch.nn as nn
from typing import Optional, Tuple

from .backbone import DeepfakeDetector


class TemporalDetector(nn.Module):
    """视频级时序检测器。

    Args:
        backbone: 预训练的 MobileNetV3-Small 骨干 (DeepfakeDetector)
        feature_dim: 骨干输出特征维度 (默认 576)
        hidden_dim: LSTM 隐藏层维度 (默认 128)
        num_layers: LSTM 层数 (默认 1)
        num_classes: 分类数 (默认 2)
        dropout: LSTM dropout
        bidirectional: 是否双向 LSTM
        freeze_backbone: 是否冻结骨干网络
    """

    def __init__(
        self,
        backbone: Optional[DeepfakeDetector] = None,
        feature_dim: int = 576,
        hidden_dim: int = 128,
        num_layers: int = 1,
        num_classes: int = 2,
        dropout: float = 0.3,
        bidirectional: bool = False,
        freeze_backbone: bool = False,
    ):
        super().__init__()

        # 骨干网络
        if backbone is not None:
            self.backbone = backbone
        else:
            self.backbone = DeepfakeDetector(pretrained=True, num_classes=num_classes)

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1

        # 1-layer LSTM
        self.lstm = nn.LSTM(
            input_size=feature_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )

        # 分类头
        lstm_output_dim = hidden_dim * self.num_directions
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(lstm_output_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout * 0.5),
            nn.Linear(64, num_classes),
        )

        self._init_weights()

    def _init_weights(self):
        """初始化 LSTM 和分类头权重。"""
        for name, param in self.lstm.named_parameters():
            if "weight" in name:
                nn.init.xavier_uniform_(param)
            elif "bias" in name:
                nn.init.zeros_(param)
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def extract_frame_features(self, frames: torch.Tensor) -> torch.Tensor:
        """逐帧提取特征 (共享 backbone 权重)。

        Args:
            frames: (B*T, C, H, W) 或 (B, T, C, H, W)

        Returns:
            (B*T, feature_dim) 或 (B, T, feature_dim) 特征向量
        """
        original_shape = frames.shape
        if frames.dim() == 5:
            B, T, C, H, W = frames.shape
            frames = frames.reshape(B * T, C, H, W)
            B_T = B * T
        else:
            B_T, C, H, W = frames.shape

        features = self.backbone.extract_features(frames)  # (B*T, feature_dim)

        if len(original_shape) == 5:
            features = features.reshape(B, T, self.feature_dim)

        return features

    def forward(
        self, frames: torch.Tensor, return_features: bool = False
    ) -> torch.Tensor:
        """前向传播。

        Args:
            frames: (B, T, C, H, W) 视频 clip，T 为帧数
            return_features: 是否同时返回时序特征

        Returns:
            (B, num_classes) 分类 logits
        """
        B, T, C, H, W = frames.shape

        # Step 1: 逐帧提取特征
        frame_feats = self.extract_frame_features(frames)  # (B, T, 576)

        # Step 2: LSTM 时序建模
        # 初始化隐藏状态
        h0 = torch.zeros(
            self.num_layers * self.num_directions, B, self.hidden_dim,
            device=frames.device, dtype=frames.dtype
        )
        c0 = torch.zeros(
            self.num_layers * self.num_directions, B, self.hidden_dim,
            device=frames.device, dtype=frames.dtype
        )

        lstm_out, (hn, cn) = self.lstm(frame_feats, (h0, c0))  # lstm_out: (B, T, 128*D)

        # Step 3: 取最后一帧的 hidden state
        if self.bidirectional:
            last_hidden = torch.cat(
                (hn[-2, :, :], hn[-1, :, :]), dim=1
            )  # (B, 256)
        else:
            last_hidden = hn[-1, :, :]  # (B, 128)

        # Step 4: 分类
        logits = self.classifier(last_hidden)  # (B, 2)

        if return_features:
            return logits, lstm_out
        return logits

    def predict_clip(self, frames: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """预测 clip 的真伪概率。

        Returns:
            probs: (B, 2) softmax 概率
            fake_prob: (B,) fake 类概率
        """
        logits = self.forward(frames)
        probs = torch.softmax(logits, dim=1)
        return probs, probs[:, 1]


def create_temporal_model(
    backbone: DeepfakeDetector,
    config: Optional[dict] = None,
) -> TemporalDetector:
    """工厂函数：根据配置创建时序检测器。"""
    cfg = config or {}
    temporal_cfg = cfg.get("temporal", {})
    return TemporalDetector(
        backbone=backbone,
        feature_dim=temporal_cfg.get("feature_dim", 576),
        hidden_dim=temporal_cfg.get("hidden_dim", 128),
        num_layers=temporal_cfg.get("num_layers", 1),
        dropout=temporal_cfg.get("dropout", 0.3),
        bidirectional=temporal_cfg.get("bidirectional", False),
        freeze_backbone=temporal_cfg.get("freeze_backbone", False),
    )
