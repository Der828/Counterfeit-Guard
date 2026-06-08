# Exp004: Cross-Domain Generalization — FF++ -> Celeb-DF v2

**Date**: 2026-06-08
**Goal**: Test whether FF++-trained models generalize to Celeb-DF v2

## Setup

| Item | Value |
|------|-------|
| Training domain | FF++ C23 (1000 real + 4000 fake videos) |
| Test domain | Celeb-DF v2 (300 YouTube-real + 5639 synthesis) |
| Test subset | 100 real + 100 fake videos, 1955 face crops |
| Models | Supervised (AUC 0.9963 on FF++) + Unsupervised (AUC 0.9984 on FF++) |

## Results

| Model | FF++ (in-domain) | Celeb-DF (cross-domain) | Drop |
|------|------|------|------|
| Supervised | AUC 0.9963 | AUC 0.6331 | -0.3632 |
| Unsupervised | AUC 0.9984 | AUC 0.6240 | -0.3744 |

## M4 Milestone

**Threshold**: Cross-domain AUC > 0.70
**Result**: FAIL (best AUC = 0.6331)

## Analysis

The ~36-point AUC drop is consistent with published cross-domain deepfake detection results.
FF++ manipulations (Deepfakes, Face2Face, FaceSwap, NeuralTextures) differ significantly
from Celeb-DF synthesis in generation quality, post-processing, and compression.

## Risk Mitigation (from PLAN.md)

| Risk | Action |
|------|--------|
| Cross-domain AUC below expectation | Increase data diversity + frequency augmentation |
| Model overfits FF++ artifacts | Train joint FF++ + Celeb-DF model (semi-supervised) |

## Next Steps

1. Mix Celeb-DF real samples into training data for domain adaptation
2. Test with optical flow features (Phase 2 deferred item)
3. Frame-level temporal consistency analysis (Week 7)
