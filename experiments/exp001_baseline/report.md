# Exp001: 有监督基线

**日期**: 2026-06-07
**目标**: 建立精度天花板，验证 MobileNetV3-Small 在 FF++ C23 上的检测能力

## 配置

| 参数 | 值 |
|------|-----|
| 模型 | MobileNetV3-Small (ImageNet pretrained) |
| 参数量 | 1,001,122 |
| 输入尺寸 | 224x224 |
| Batch size | 16 (grad accum x2 = 等效32) |
| 精度 | FP16 mixed |
| Epochs | 30 |
| 优化器 | AdamW, lr=1e-4, weight_decay=1e-4 |
| 调度器 | CosineAnnealingLR |
| 损失函数 | CrossEntropy (label_smoothing=0.1) |
| 数据增强 | RandomFlip + ColorJitter + RandomResizedCrop |

## 数据

| 类别 | 训练集 | 验证集 | 总计 |
|------|------|------|------|
| Real | 3400 | 587 | 3987 |
| Fake | 3377 | 608 | 3985 |
| 合计 | 6777 | 1195 | 7972 |

## 结果

| 指标 | 值 |
|------|------|
| **Val AUC** | **0.9963** |
| Val Accuracy | 96.65% |
| Train Accuracy | 96.76% |
| Best epoch | 28 |
| 训练时间 | ~15 min (RTX 4060 Laptop) |

## 结论

MobileNetV3-Small 在 FF++ C23 上有监督条件下达到 AUC 0.9963，
远超计划 M1 门槛 (AUC > 0.92)。

## 模型文件

checkpoints/best.pt — epoch 28, AUC 0.9963
