# Exp004: Cross-Domain Generalization — FF++ <-> Celeb-DF v2

**Date**: 2026-06-08
**Goal**: Evaluate cross-domain generalization between FF++ and Celeb-DF v2

## Datasets

| Domain | Real | Fake | Faces Used |
|--------|------|------|------------|
| FF++ C23 | 1000 videos | 4000 videos | 3987 + 3985 = 7972 |
| Celeb-DF v2 | 890 videos | 5639 videos | 974 + 981 = 1955 |
| Mixed | — | — | 4961 + 4966 = 9927 |

## Models

| Model | Training Data | Labels |
|-------|---------------|--------|
| Supervised FF++ | FF++ only | Ground truth |
| Unsupervised FF++ | FF++ only | Plan A pseudo-labels (99.4% acc) |
| Mixed | FF++ + Celeb-DF | Plan A pseudo-labels (91.0% acc) |

## Cross-Domain Evaluation Matrix

| Model | FF++ AUC | Celeb-DF AUC |
|-------|----------|-------------|
| Supervised FF++ | **0.9987** | **0.6510** |
| Unsupervised FF++ | 0.9543 | 0.6304 |
| Mixed (FF++ + Celeb) | 0.9422 | 0.5600 |

## Analysis

1. **Intra-domain** (FF++ -> FF++): Near-perfect (0.9987 supervised, 0.9543 unsupervised)
2. **Cross-domain** (FF++ -> Celeb-DF): ~35pt AUC drop across all models
3. **Mixed training hurts**: Adding Celeb-DF pseudo-labels (91% acc) to FF++ training
   drags FF++ AUC from 0.954 to 0.942 AND Celeb-DF AUC from 0.630 to 0.560.
   Noisy pseudo-labels from the weaker domain degraded overall performance.

## M4 Milestone

**Threshold**: Cross-domain AUC > 0.70
**Best result**: 0.6510 (Supervised FF++ -> Celeb-DF)
**Status**: NOT MET

The ~35pt cross-domain drop is consistent with published results in the field.
FF++ manipulations (Deepfakes, Face2Face, FaceSwap, NeuralTextures) and Celeb-DF
synthesis use fundamentally different generation pipelines, making features
non-transferable without explicit domain adaptation.

## Reverse Cross-Domain

Celeb-DF -> FF++ was not feasible due to insufficient Celeb-DF-only training data
(1955 faces vs 7972 FF++ faces). A dedicated Celeb-DF model would require
more training samples.

## Conclusions

1. MobileNetV3-Small generalizes poorly across deepfake domains (expected)
2. Supervised model is best cross-domain performer (0.651 AUC)
3. Mixed training with noisy pseudo-labels is harmful
4. Future work: domain adaptation, temporal features (Week 7), or data augmentation
