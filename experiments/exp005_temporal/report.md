# Experiment 005: Temporal Detection Module

**Date**: 2026-06-08
**Phase**: 阶段三 第7周 Day 4-5

---

## Objective
Train and evaluate the TemporalDetector (MobileNetV3-Small + 1-layer LSTM)
for video-level deepfake detection, comparing against the frame-level baseline.

## Model Architecture
- Backbone: MobileNetV3-Small (frozen, 1,001,122 params)
- Temporal: 1-layer LSTM (576→128 hidden)
- Classifier: Linear(128→64→2) with dropout=0.3
- Total: 1,370,980 params (369,858 trainable)

## Training Configuration
| Parameter | Value |
|-----------|-------|
| Batch size | 8 |
| Gradient accumulation | 2 (effective batch=16) |
| Frames per clip | 8 |
| Precision | FP16 (torch.amp) |
| Optimizer | AdamW (lr=1e-4, wd=1e-4) |
| Scheduler | CosineAnnealing (T_max=30) |
| Early stopping | patience=8 |
| Peak VRAM | 0.11 GB |

## Dataset
| Split | Real Videos | Fake Videos | Total Clips |
|-------|-------------|-------------|-------------|
| Train | 169 | 169 | 338 |
| Val | 30 | 30 | 60 |
| Full | 199 | 199 | 398 |

## Results

### Validation (60 clips)
| Metric | Frame-level | Temporal |
|--------|-------------|----------|
| AUC | 1.0000 | 1.0000 |
| AP | 1.0000 | 1.0000 |
| Agreement | — | 98.33% |
| Mean Confidence | 0.7451 | 0.6338 |

### Full-set (398 clips)
| Metric | Frame-level | Temporal |
|--------|-------------|----------|
| AUC | 1.0000 | 0.9998 |
| REAL mean prob | 0.1104 | 0.3035 |
| FAKE mean prob | 0.8442 | 0.9209 |

## Analysis

1. **On FF++, temporal does not improve over frame-level**: The backbone already
   achieves near-perfect frame-level classification (AUC 0.9963). The LSTM
   maintains this performance but cannot add value when individual frames are
   already perfectly discriminative.

2. **Temporal model is less confident on real videos**: Mean real probability
   shifted from 0.11 (very confident real) to 0.30 (moderate). The LSTM
   introduces some uncertainty, possibly because it sees frame-to-frame
   variation in real videos as suspicious patterns.

3. **Training is extremely fast**: 9 epochs in ~4.5 minutes. The small model
   (370K trainable params) converges rapidly on this simple task.

4. **Real value expected on cross-domain**: The temporal module's true benefit
   should appear on harder datasets (Celeb-DF) where frame-level features are
   less discriminative and temporal inconsistencies become a useful signal.

## Conclusion
TemporalDetector is functional and trainable within VRAM constraints. However,
FF++ is too easy for the frame-level backbone to show a temporal benefit.
Cross-domain evaluation (Celeb-DF) is needed to assess real temporal value.
## Day 6-7: Temporal Consistency Analysis

### Implementation
- src/explanation/temporal_curve.py (230 lines)
  - TemporalConsistencyAnalyzer: per-clip and per-video analysis
  - nalyze_clip(): frame-by-frame LSTM hidden state → confidence curve
  - compare_real_vs_fake(): aggregate statistics across video sets
  - plot_confidence_curve(): matplotlib visualization

### Metrics Computed
| Metric | Description |
|--------|-------------|
| Variance | Confidence variance across frames (lower = more consistent) |
| Max Jump | Largest frame-to-frame confidence change |
| Trend | Linear slope of confidence over the clip |
| Prediction Flips | Number of class-label changes across frames |
| Consistency Score | Composite score (1 = perfectly consistent) |

### Results (FF++ Validation, 60 clips)

| Metric | REAL (n=30) | FAKE (n=30) | AUC |
|--------|-------------|-------------|-----|
| Consistency Score | 0.987 ± 0.036 | 0.989 ± 0.009 | 0.28 |
| Variance | 0.0018 ± 0.0010 | 0.0053 ± 0.0045 | **0.77** |
| Max Jump | 0.060 ± 0.018 | 0.121 ± 0.070 | — |
| Mean Fake Prob | 0.333 ± 0.051 | 0.885 ± 0.036 | — |

### Key Findings

1. **Temporal variance is a useful supplementary signal** (AUC 0.77).
   Fake videos show ~3x higher frame-to-frame variance than real videos,
   even when both are correctly classified. This can be leveraged for
   explainability (highlighting unstable regions) and as a tiebreaker
   for ambiguous cases.

2. **Consistency score is not discriminative on FF++**. Both real and fake
   clips are highly consistent because the backbone is too strong — it
   confidently labels every frame correctly. The consistency metric
   becomes valuable when the backbone is less certain (cross-domain).

3. **Fake videos show directional trends**. Mean |trend| for fake (0.0225)
   is higher than real (0.0151), suggesting fake videos have a slight
   upward drift in fake probability as the LSTM accumulates evidence.

4. **Real videos sometimes trigger prediction flips** (4/30 clips had at
   least one frame below 0.5), while fake videos never did. This is
   because the temporal model is less confident on real videos overall.

### Integration with Explainability (Phase 4)
The confidence curve data will feed into:
- Grad-CAM overlay on frames with high variance
- Structured reports showing per-frame confidence
- Visual indicators for suspicious temporal patterns
---

## 审计补齐 (2026-06-08)

### Gap 1: Celeb-DF 跨域时序评估

**方法**: FF++ 训练的 TemporalDetector → Celeb-DF 195 clips (97 real + 98 fake)

| Metric | Frame-level | Temporal | Δ |
|--------|------------|----------|---|
| AUC | 0.6794 | 0.6535 | -0.0259 |
| AP | 0.6230 | 0.5935 | -0.0295 |
| Accuracy | 51.79% | 54.87% | +3.08% |
| REAL acc | 90.72% | 79.38% | -11.34% |
| FAKE acc | 13.27% | 30.61% | +17.35% |

**分析**: 时序模块在跨域场景下没有提升AUC，反而略微下降。但出现了一个有趣的现象——时序模型对伪造视频的检出率提升了17个百分点（13%→31%），代价是对真实视频的误判增加了11个百分点。这说明LSTM在聚合弱特征时倾向于"宁可错杀"——当帧级特征不够强时，时序累积容易把真实视频的帧间变化也当成伪造信号。

**核心结论**: 跨域泛化的瓶颈在backbone，不在时序。LSTM不能弥补特征表示的域偏移。

### Gap 2: FF++ 独立Test Set评估

**方法**: 从199个可用视频中预留30+30作为完全独立的test set（train:139+139, val:30+30, test:30+30）

| Metric | Frame-level | Temporal |
|--------|-------------|----------|
| AUC | 1.0000 | 1.0000 |
| Accuracy | 100.00% | 98.33% |
| REAL acc | 100.00% | 96.67% |
| FAKE acc | 100.00% | 100.00% |

**分析**: Test set上两个模型仍然近乎完美。时序模型在1个真实clip上误判——与之前观察到的一致，时序模型对真实视频的置信度偏低。但AUC不受影响（排序仍然正确）。

### 终版M4评估

| 数据集 | 帧级AUC | 时序AUC | M4标准(AUC>0.70) |
|--------|---------|---------|-------------------|
| FF++ (held-out test) | 1.0000 | 1.0000 | ✅ |
| Celeb-DF (cross-domain) | 0.6794 | 0.6535 | ❌ 未达标 |

M4里程碑未达成，但差距明确——0.65 vs 0.70。这与学术界报告一致（FF++→Celeb-DF域偏移通常导致15-35点AUC下降）。
