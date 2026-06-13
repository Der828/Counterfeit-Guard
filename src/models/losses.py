'''
损失函数模块 — 含 ArcFace、Focal Loss、LabelSmoothing CE。
'''
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    '''Focal Loss — 缓解类别不平衡和伪标签噪声。'''

    def __init__(self, gamma: float = 2.0, alpha: float = 0.25, reduction: str = 'mean'):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


class LabelSmoothingCrossEntropy(nn.Module):
    '''带标签平滑的交叉熵。'''

    def __init__(self, smoothing: float = 0.1):
        super().__init__()
        self.smoothing = smoothing
        self.confidence = 1.0 - smoothing

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(inputs, dim=-1)
        n_classes = inputs.size(-1)
        with torch.no_grad():
            true_dist = torch.zeros_like(log_probs)
            true_dist.fill_(self.smoothing / (n_classes - 1))
            true_dist.scatter_(1, targets.unsqueeze(1), self.confidence)
        return torch.mean(torch.sum(-true_dist * log_probs, dim=-1))


class ArcFaceLoss(nn.Module):
    '''Additive Angular Margin Loss (ArcFace)。

    输入为 cosine logits (cos θ), 而非标准 logits。
    内部强制 FP32 计算以防止 AMP 下的数值溢出。

    公式: L = -log( e^{s·cos(θ_y+m)} / (e^{s·cos(θ_y+m)} + Σ_{j≠y} e^{s·cos(θ_j)}) )

    Args:
        s: scale factor (默认 30.0, 小数据集适度降低)
        m: angular margin in radians (默认 0.5)
    '''

    def __init__(self, s: float = 30.0, m: float = 0.5):
        super().__init__()
        self.s = s
        self._margin = m
        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        self.th = math.cos(math.pi - m)  # 当 θ+m > π 时的阈值

    def forward(self, cosine: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # ★ 强制 FP32，防止 FP16 下 cos/sin 计算溢出
        with torch.amp.autocast('cuda', enabled=False):
            cosine = cosine.float()

            # sin θ = sqrt(1 - cos²θ)
            sine = torch.sqrt((1.0 - cosine.pow(2)).clamp(0, 1))

            # cos(θ + m) = cosθ·cos_m - sinθ·sin_m
            phi = cosine * self.cos_m - sine * self.sin_m

            # 当 θ + m > π 时，用 cos(θ) - m*sin(m) 替代
            phi = torch.where(cosine > self.th, phi, cosine - self.sin_m * self._margin)

            # One-hot: 仅对正确类别注入 margin
            one_hot = torch.zeros_like(cosine)
            one_hot.scatter_(1, labels.view(-1, 1).long(), 1)

            output = one_hot * phi + (1 - one_hot) * cosine
            output *= self.s

        return F.cross_entropy(output, labels)


def build_loss(config: dict) -> nn.Module:
    '''根据配置构建损失函数。'''
    name = config.get('name', 'cross_entropy')

    if name == 'focal':
        return FocalLoss(
            gamma=config.get('gamma', 2.0),
            alpha=config.get('alpha', 0.25),
        )
    elif name == 'cross_entropy':
        smoothing = config.get('label_smoothing', 0.0)
        if smoothing > 0:
            return LabelSmoothingCrossEntropy(smoothing=smoothing)
        return nn.CrossEntropyLoss()
    elif name == 'arcface':
        return ArcFaceLoss(
            s=config.get('s', 30.0),
            m=config.get('m', 0.5),
        )
    else:
        raise ValueError(f'未知损失函数: {name}')
