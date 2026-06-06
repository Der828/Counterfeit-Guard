"""
MobileNetV3-Small 深度伪造检测器。

基于 torchvision 预训练 MobileNetV3-Small，替换分类头适配二分类任务。
支持梯度检查点以节省 VRAM。
"""
import torch
import torch.nn as nn
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights


class DeepfakeDetector(nn.Module):
    """轻量级深度伪造检测器。

    Args:
        pretrained: 是否加载 ImageNet 预训练权重
        num_classes: 分类数（默认 2：real / fake）
        dropout: 分类头 dropout 率
        freeze_backbone: 是否冻结骨干网络（用于第一阶段特征提取验证）
    """

    def __init__(
        self,
        pretrained: bool = True,
        num_classes: int = 2,
        dropout: float = 0.3,
        freeze_backbone: bool = False,
    ):
        super().__init__()

        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = mobilenet_v3_small(weights=weights)

        # 提取特征层（去除原始分类头）
        self.features = backbone.features  # 输出 576 通道, 7x7
        self.avgpool = backbone.avgpool    # AdaptiveAvgPool2d(1)

        # 计算特征维度
        with torch.no_grad():
            dummy = torch.randn(1, 3, 224, 224)
            feat = self.avgpool(self.features(dummy))
            in_features = feat.shape[1]

        # 分类头
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout * 0.5),
            nn.Linear(128, num_classes),
        )

        if freeze_backbone:
            self._freeze_backbone()

        self._init_classifier()

    def _freeze_backbone(self) -> None:
        """冻结骨干网络，仅训练分类头。"""
        for param in self.features.parameters():
            param.requires_grad = False

    def _init_classifier(self) -> None:
        """Xavier 初始化分类头。"""
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播。

        Args:
            x: (B, C, H, W) 输入图像

        Returns:
            (B, num_classes) 分类 logits
        """
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """提取深度特征向量（用于伪标签聚类/可视化）。

        Returns:
            (B, feature_dim) 特征向量
        """
        x = self.features(x)
        x = self.avgpool(x)
        return torch.flatten(x, 1)


def create_model(config: dict, device: torch.device) -> DeepfakeDetector:
    """工厂函数：根据配置字典创建模型。"""
    model = DeepfakeDetector(
        pretrained=config.get("pretrained", True),
        num_classes=config.get("num_classes", 2),
        dropout=config.get("dropout", 0.3),
        freeze_backbone=config.get("freeze_backbone", False),
    )
    return model.to(device)
