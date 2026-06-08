'''
Temporal vs Frame-level comparison evaluation.

Evaluates both models on video-level metrics using the temporal val set.
Frame-level: average per-frame scores → video prediction.
Temporal: direct clip classification → video prediction.
'''
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.backbone import DeepfakeDetector
from src.models.temporal import TemporalDetector
from src.data.clip_dataset import create_temporal_dataloaders


def evaluate():
    device = torch.device('cuda')

    # Load frame-level model
    print('Loading frame-level model...')
    frame_model = DeepfakeDetector(pretrained=False, num_classes=2)
    ckpt = torch.load('checkpoints/best.pt', map_location=device, weights_only=True)
    frame_model.load_state_dict(ckpt['model_state_dict'], strict=False)
    frame_model.to(device)
    frame_model.eval()
    print('  Frame AUC (from ckpt): %.4f' % ckpt.get('best_metric', 0.0))

    # Load temporal model
    print('Loading temporal model...')
    temporal_model = TemporalDetector(
        backbone=DeepfakeDetector(pretrained=False, num_classes=2),
        feature_dim=576, hidden_dim=128, num_layers=1,
        dropout=0.3, bidirectional=False, freeze_backbone=True,
    ).to(device)
    t_ckpt = torch.load('checkpoints/temporal/best.pt', map_location=device, weights_only=True)
    temporal_model.load_state_dict(t_ckpt['model_state_dict'])
    temporal_model.eval()
    print('  Temporal AUC (from ckpt): %.4f' % t_ckpt.get('best_auc', 0.0))

    # Get dataloaders
    _, val_loader = create_temporal_dataloaders(
        data_root='data/processed',
        mapping_path='data/processed/video_frames.json',
        batch_size=8, frames_per_clip=8, num_workers=0,
    )

    # Collect predictions
    frame_probs_all = []
    temporal_probs_all = []
    all_labels = []

    print('\nEvaluating %d batches...' % len(val_loader))
    with torch.no_grad():
        for clips, labels in val_loader:
            clips = clips.to(device)  # (B, T, C, H, W)
            labels_np = labels.numpy()

            # Frame-level: iterate over T dimension
            B, T, C, H, W = clips.shape
            frame_scores = []
            for t in range(T):
                frame = clips[:, t, :, :, :]  # (B, C, H, W)
                with torch.amp.autocast('cuda'):
                    logits = frame_model(frame)
                probs = torch.softmax(logits, dim=1)[:, 1]  # (B,)
                frame_scores.append(probs.cpu().numpy())
            frame_video_prob = np.stack(frame_scores, axis=1).mean(axis=1)  # (B,)

            # Temporal: direct
            with torch.amp.autocast('cuda'):
                logits = temporal_model(clips)
            temporal_video_prob = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()  # (B,)

            frame_probs_all.append(frame_video_prob)
            temporal_probs_all.append(temporal_video_prob)
            all_labels.append(labels_np)

    frame_probs = np.concatenate(frame_probs_all)
    temporal_probs = np.concatenate(temporal_probs_all)
    labels = np.concatenate(all_labels)

    # Metrics
    print('\n' + '='*55)
    print('VIDEO-LEVEL COMPARISON (%d test clips)' % len(labels))
    print('='*55)

    frame_auc = roc_auc_score(labels, frame_probs)
    temporal_auc = roc_auc_score(labels, temporal_probs)
    frame_ap = average_precision_score(labels, frame_probs)
    temporal_ap = average_precision_score(labels, temporal_probs)

    print('%-25s %8s %8s' % ('', 'Frame', 'Temporal'))
    print('%-25s %8.4f %8.4f' % ('AUC:', frame_auc, temporal_auc))
    print('%-25s %8.4f %8.4f' % ('Average Precision:', frame_ap, temporal_ap))

    # Per-sample agreement
    frame_pred = (frame_probs > 0.5).astype(int)
    temporal_pred = (temporal_probs > 0.5).astype(int)
    agreement = (frame_pred == temporal_pred).mean()
    print('%-25s %8.2f%%' % ('Prediction agreement:', agreement * 100))

    # Confidence analysis
    frame_confidence = np.abs(frame_probs - 0.5) * 2  # 0-1 scale
    temporal_confidence = np.abs(temporal_probs - 0.5) * 2
    print('%-25s %8.4f %8.4f' % ('Mean confidence:',
          frame_confidence.mean(), temporal_confidence.mean()))

    print('='*55)
    return frame_auc, temporal_auc


if __name__ == '__main__':
    evaluate()
