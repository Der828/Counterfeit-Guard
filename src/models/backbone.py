'''
EfficientNet-B2 深度伪造检测器 + MixStyle 域泛化 + ArcFace 分类头。

基于 torchvision 预训练 EfficientNet-B2，替换分类头为 ArcFace 嵌入层。
支持 MixStyle 域泛化（训练时激活，推理时自动失效）。
'''
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import (
    mobilenet_v2, MobileNet_V2_Weights,
    efficientnet_b2, EfficientNet_B2_Weights,
)


# ═══════════════════════════════════════════════════════════════
# MixStyle — 无参数域泛化模块 (ICLR 2021)
# ═══════════════════════════════════════════════════════════════

class MixStyle(nn.Module):
    '''混合 Batch 内不同样本的特征统计量（均值和标准差），合成虚拟域。
    仅在训练时激活，推理时恒等映射。零额外参数。

    Args:
        p: 激活概率 (默认 0.5)
        alpha: Beta 分布参数，控制混合强度 (默认 0.3)
    '''

    def __init__(self, p: float = 0.5, alpha: float = 0.3):
        super().__init__()
        self.p = p
        self.alpha = alpha

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return x
        if torch.rand(1).item() > self.p:
            return x

        B = x.size(0)
        if B < 2:
            return x

        # ★ 强制 FP32: AMP 下 FP16 的 std 可能下溢为 0 → 除零 NaN
        x_fp32 = x.float()
        idx = torch.randperm(B, device=x.device)
        mu1 = x_fp32.mean(dim=[2, 3], keepdim=True)
        std1 = x_fp32.std(dim=[2, 3], keepdim=True) + 1e-8
        mu2 = mu1[idx]
        std2 = std1[idx]

        lam = torch.distributions.Beta(self.alpha, self.alpha).sample((B, 1, 1, 1))
        lam = lam.to(x.device)

        mu = lam * mu1 + (1 - lam) * mu2
        std = lam * std1 + (1 - lam) * std2

        result = std * ((x_fp32 - mu1) / std1) + mu
        return result.to(x.dtype)


# ═══════════════════════════════════════════════════════════════
# DeepfakeDetector — MobileNetV2 + MixStyle + ArcFace
# ═══════════════════════════════════════════════════════════════

class DeepfakeDetector(nn.Module):
    '''轻量级深度伪造检测器。

    架构:
        EfficientNet-B2 features (9 层)
          → MixStyle 注入 (5 个 stage 末尾)
          → Global Avg Pool → 1408-dim 特征
          → ArcFace 嵌入 (1408→128, L2 normalized)
          → 分类权重 (2×128, L2 normalized)
          → cosine logits

    训练/推理模式:
        - 训练: forward() 返回 cosine (ArcFaceLoss 输入)
        - 推理: forward() 自动乘 arcface_s, 返回 scaled logits (softmax 可用)

    Args:
        pretrained: 是否加载 ImageNet 预训练权重
        num_classes: 分类数 (默认 2: real / fake)
        dropout: 嵌入层 dropout 率
        use_mixstyle: 是否启用 MixStyle
        mixstyle_p: MixStyle 激活概率
        mixstyle_alpha: MixStyle 混合强度
        arcface_s: ArcFace scale 参数 (推理时自动应用)
        freeze_backbone: 是否冻结骨干网络
    '''

    def __init__(
        self,
        pretrained: bool = True,
        num_classes: int = 2,
        dropout: float = 0.3,
        use_mixstyle: bool = False,
        mixstyle_p: float = 0.5,
        mixstyle_alpha: float = 0.3,
        arcface_s: float = 30.0,
        freeze_backbone: bool = False,
        backbone_name: str = "efficientnet_b2",
    ):
        super().__init__()
        self.arcface_s = arcface_s
        self.use_mixstyle = use_mixstyle

        # ── Backbone selection ──
        self.backbone_name = backbone_name
        if backbone_name == "efficientnet_b2":
            weights = EfficientNet_B2_Weights.IMAGENET1K_V1 if pretrained else None
            backbone = efficientnet_b2(weights=weights)
            self.features = backbone.features  # 9 层, 输出 1408ch@7x7
            self._feature_dim = 1408
        elif backbone_name == "mobilenet_v2":
            weights = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
            backbone = mobilenet_v2(weights=weights)
            self.features = backbone.features  # 19 层, 输出 1280ch@7x7
            self._feature_dim = 1280
        else:
            raise ValueError(f"Unknown backbone: {backbone_name}")

        # ── MixStyle (注入在 resolution stage 末尾) ──
        if use_mixstyle:
            if backbone_name == "efficientnet_b2":
                self.mixstyle_indices = {1, 2, 3, 5, 7}
            else:  # mobilenet_v2
                self.mixstyle_indices = {1, 3, 6, 13, 18}
            self.mixstyles = nn.ModuleDict({
                str(i): MixStyle(mixstyle_p, mixstyle_alpha)
                for i in self.mixstyle_indices
            })
        else:
            self.mixstyle_indices = set()

        # ── ArcFace 嵌入层 ──
        self.embedding = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(self._feature_dim, 128, bias=False),
        )

        # ── ArcFace 分类权重 (L2-normalized during forward) ──
        self.arcface_weight = nn.Parameter(torch.empty(num_classes, 128))

        if freeze_backbone:
            self._freeze_backbone()

        self._init_weights()

    def _freeze_backbone(self) -> None:
        for param in self.features.parameters():
            param.requires_grad = False

    def _init_weights(self) -> None:
        for m in self.embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
        nn.init.xavier_uniform_(self.arcface_weight)

    def _forward_features(self, x: torch.Tensor) -> torch.Tensor:
        '''逐层前向 + MixStyle 注入。'''
        for i, layer in enumerate(self.features):
            x = layer(x)
            if self.use_mixstyle and i in self.mixstyle_indices:
                x = self.mixstyles[str(i)](x)
        return x

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> torch.Tensor:
        '''前向传播。

        Args:
            x: (B, 3, 224, 224)
            return_features: 若 True, 返回 (cosine, embed_norm)

        Returns:
            训练时: (B, num_classes) cosine ∈ [-1, 1]
            推理时: (B, num_classes) scaled logits = s * cosine
        '''
        feat = self._forward_features(x)
        feat = F.adaptive_avg_pool2d(feat, 1).flatten(1)  # (B, feat_dim)

        embed = self.embedding(feat)                         # (B, 128)
        embed_norm = F.normalize(embed, p=2, dim=1)          # L2 normalized

        weight_norm = F.normalize(self.arcface_weight, p=2, dim=1)  # (2, 128)
        cosine = F.linear(embed_norm, weight_norm)           # (B, 2), cos θ

        if return_features:
            return cosine, embed_norm

        # 推理时还原 ArcFace scale (训练时 loss 内部处理)
        if not self.training:
            cosine = self.arcface_s * cosine

        return cosine

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        '''提取深度特征向量 (向后兼容，用于伪标签聚类/可视化)。

        Returns:
            (B, feat_dim) 原始特征 (ArcFace 嵌入之前)
        '''
        feat = self._forward_features(x)
        feat = F.adaptive_avg_pool2d(feat, 1).flatten(1)
        return feat


# ═══════════════════════════════════════════════════════════════
# 工厂函数
# ═══════════════════════════════════════════════════════════════

def create_model(config: dict, device: torch.device) -> DeepfakeDetector:
    '''根据配置字典创建模型。'''
    model = DeepfakeDetector(
        pretrained=config.get('pretrained', True),
        num_classes=config.get('num_classes', 2),
        dropout=config.get('dropout', 0.3),
        use_mixstyle=config.get('use_mixstyle', False),
        mixstyle_p=config.get('mixstyle_p', 0.5),
        mixstyle_alpha=config.get('mixstyle_alpha', 0.3),
        arcface_s=config.get('arcface_s', 30.0),
        freeze_backbone=config.get('freeze_backbone', False),
        backbone_name=config.get('backbone', 'efficientnet_b2'),
    )
    return model.to(device)
