# Exp005: Temporal Module — MobileNetV3 + LSTM

**Date**: 2026-06-08
**Goal**: Implement video-level detection via 1-layer LSTM on top of MobileNetV3

## Architecture

```
Clip (B, T=8, 3, 224, 224)
  -> MobileNetV3-Small per-frame (shared weights) -> (B, T, 576)
  -> 1-layer LSTM (576 -> 128 hidden, unidirectional) -> (B, T, 128)
  -> Last hidden state -> (B, 128)
  -> Linear(128, 64) + ReLU + Dropout -> (B, 64)
  -> Linear(64, 2) -> classification logits
```

## Parameter Budget

| Component | Params |
|-----------|--------|
| Backbone (MobileNetV3-Small) | 1,001,122 |
| LSTM (1-layer, 576->128) | 361,472 |
| Classifier head | 8,386 |
| **Total** | **1,370,980** |

Frozen backbone: only 369,858 params trainable (27%)

## VRAM Budget

| Mode | Batch | Frames | VRAM Peak |
|------|-------|--------|-----------|
| Inference (FP32) | 4 | 8 | 0.09 GB |
| Training (FP16, frozen bb) | 8 | 8 | 0.11 GB |
| Estimated full training (FP16) | 8 | 8 | ~5 GB |

Well within 8GB laptop GPU budget.

## Verification

| Test | Result |
|------|--------|
| Forward pass (4,8,3,224,224) -> (4,2) | PASS |
| predict_clip utility | PASS |
| Gradient computation + optimizer step | PASS |
| Freeze backbone mode | PASS |
| BOM-free source file | PASS |


## Next: Week 7 Days 4-5 — Video-level training
