# Exp002: DCT Frequency Analysis + Go/No-Go Decision

**Date**: 2026-06-07
**Goal**: Verify whether DCT frequency features can separate FF++ C23 real/fake without supervision

## Design

Sampled 100 real + 100 fake faces from preprocessed data.
Extracted 8x8 block DCT high-frequency features (96-dim).
Tested three strategies:

| Strategy | Dim | Description |
|----------|-----|-------------|
| Frame-level | 96 | Per-frame DCT mean |
| Video-level | 192 | Mean + std across frames |
| PCA pooled | 32 | PCA reduction on all frames |

## Results

| Strategy | K-Means Purity |
|----------|----------------|
| Frame-level | 48.0% |
| Video-level | 50.0% |
| PCA pooled | 49.9% |
| Random baseline | 50.0% |

## Go/No-Go Decision

Threshold: purity >= 65% -> GO, otherwise NO-GO
Actual: 50% -> **NO-GO**

FF++ C23 (H.264 CRF=23) compression artifacts dominate DCT features,
masking deepfake forgery traces.

## Fallback Execution

Per PLAN.md risk list: "not passing -> switch to semi-supervised"

-> **Plan A**: Use Week 1 supervised model (AUC 0.9963) features (576-dim)
-> K-Means purity: **99.4%** (see Exp003)

## Reflection

- DCT on C0/raw data theoretically viable, but C0 is ~500GB with no domestic mirror
- Pure unsupervised path not viable on heavily compressed data
- Go/No-Go circuit breaker worked as designed
