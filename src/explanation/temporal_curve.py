'''
Temporal consistency analysis for video-level deepfake detection.

Generates frame-by-frame confidence curves and computes consistency
metrics that can help distinguish real from fake videos based on
temporal coherence of model predictions.

Key insight: Real videos tend to have consistent model confidence
across frames, while fake videos may show abrupt changes or drift
due to frame-level manipulation artifacts.
'''
import numpy as np
import torch
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
from pathlib import Path


class TemporalConsistencyAnalyzer:
    '''Analyze temporal consistency of model predictions across frames.

    Args:
        model: TemporalDetector or DeepfakeDetector (backbone)
        device: torch device
        use_temporal: if True, use LSTM hidden states; else frame-level only
    '''

    def __init__(self, model, device: torch.device, use_temporal: bool = True):
        self.model = model
        self.device = device
        self.use_temporal = use_temporal

    @torch.no_grad()
    def analyze_clip(
        self, clip: torch.Tensor
    ) -> Dict[str, object]:
        '''Analyze a single video clip.

        Args:
            clip: (T, C, H, W) or (1, T, C, H, W) video clip

        Returns:
            dict with:
                - frame_probs: (T, 2) per-frame softmax probabilities
                - fake_confidences: (T,) fake-class confidence per frame
                - consistency_score: float (higher = more consistent)
                - variance: float (confidence variance across frames)
                - max_jump: float (max frame-to-frame confidence change)
                - trend: float (linear trend slope of confidence)
                - mean_confidence: float
                - prediction_flips: int (number of class prediction changes)
        '''
        # Ensure 4D input (T, C, H, W)
        if clip.dim() == 5:
            clip = clip.squeeze(0)
        T = clip.shape[0]

        clip = clip.to(self.device)
        frame_probs = []

        if self.use_temporal and hasattr(self.model, 'extract_frame_features'):
            # Use temporal model: get per-frame features → LSTM hidden states
            self.model.eval()
            with torch.amp.autocast('cuda'):
                # Extract frame features
                frame_feats = self.model.extract_frame_features(
                    clip.unsqueeze(0)
                )  # (1, T, 576)

                # Run LSTM step by step to get per-timestep outputs
                B = 1
                h = torch.zeros(
                    self.model.num_layers * self.model.num_directions,
                    B, self.model.hidden_dim,
                    device=self.device, dtype=frame_feats.dtype
                )
                c = torch.zeros_like(h)

                lstm_outs = []
                for t in range(T):
                    ft = frame_feats[:, t:t+1, :]  # (1, 1, 576)
                    out, (h, c) = self.model.lstm(ft, (h, c))
                    lstm_outs.append(out.squeeze(1))  # (1, 128*D)

                lstm_seq = torch.cat(lstm_outs, dim=0)  # (T, 128*D)

                # Classify at each timestep
                logits = self.model.classifier(lstm_seq)  # (T, 2)
                probs = torch.softmax(logits, dim=1)  # (T, 2)
                frame_probs = probs.cpu().numpy()
        else:
            # Frame-level only: run backbone per frame
            self.model.eval()
            with torch.amp.autocast('cuda'):
                B = clip.unsqueeze(0) if clip.dim() == 3 else clip
                for t in range(T):
                    frame = clip[t:t+1]  # (1, C, H, W)
                    logits = self.model(frame)
                    probs = torch.softmax(logits, dim=1)
                    frame_probs.append(probs.cpu().numpy())
                frame_probs = np.concatenate(frame_probs, axis=0)

        fake_confidences = frame_probs[:, 1]  # fake class prob

        # Consistency metrics
        variance = float(np.var(fake_confidences))
        max_jump = float(np.max(np.abs(np.diff(fake_confidences)))) if T > 1 else 0.0

        # Linear trend
        if T > 1:
            x = np.arange(T)
            slope = np.polyfit(x, fake_confidences, 1)[0]
            trend = float(slope)
        else:
            trend = 0.0

        # Prediction flips
        preds = (fake_confidences > 0.5).astype(int)
        flips = int(np.sum(np.abs(np.diff(preds)))) if T > 1 else 0

        mean_conf = float(np.mean(fake_confidences))

        # Consistency score: higher = more temporally consistent
        # Inverse of (normalized variance + normalized flips)
        norm_var = min(variance / 0.25, 1.0)  # normalize: 0.25 = max var for [0,1]
        norm_flips = flips / max(T - 1, 1)
        consistency_score = float(1.0 - 0.5 * norm_var - 0.5 * norm_flips)

        return {
            'frame_probs': frame_probs,
            'fake_confidences': fake_confidences.tolist(),
            'consistency_score': consistency_score,
            'variance': variance,
            'max_jump': max_jump,
            'trend': trend,
            'mean_confidence': mean_conf,
            'prediction_flips': flips,
        }

    def analyze_video(
        self, clip_paths: List[str], stride: int = 1
    ) -> Dict:
        '''Analyze a full video by sliding clips.

        Args:
            clip_paths: list of frame image paths for the video
            stride: frame stride for sliding windows

        Returns:
            Aggregated consistency metrics across all clips
        '''
        import cv2

        frames = []
        for p in clip_paths:
            img = cv2.imread(p)
            if img is not None:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, (224, 224))
                frames.append(img)

        if len(frames) < 2:
            return {'error': 'Too few frames'}

        # Build tensor
        frames_t = torch.from_numpy(np.stack(frames, 0)).permute(0, 3, 1, 2).float() / 255.0
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        frames_t = (frames_t - mean) / std

        # Sliding windows
        T = 8  # clip length
        results = []
        for i in range(0, len(frames) - T + 1, stride):
            clip = frames_t[i:i+T]
            r = self.analyze_clip(clip)
            results.append(r)

        # Aggregate
        all_consistency = [r['consistency_score'] for r in results]
        all_variance = [r['variance'] for r in results]
        all_jumps = [r['max_jump'] for r in results]

        return {
            'n_clips': len(results),
            'mean_consistency': float(np.mean(all_consistency)),
            'std_consistency': float(np.std(all_consistency)),
            'mean_variance': float(np.mean(all_variance)),
            'mean_max_jump': float(np.mean(all_jumps)),
            'per_clip_results': results,
        }

    def compare_real_vs_fake(
        self,
        real_videos: List[List[str]],
        fake_videos: List[List[str]],
    ) -> Dict:
        '''Compare temporal consistency between real and fake video sets.

        Returns:
            dict with per-class statistics and separability metrics
        '''
        real_results = [self.analyze_video(v) for v in real_videos]
        fake_results = [self.analyze_video(v) for v in fake_videos]

        real_cons = [r['mean_consistency'] for r in real_results if 'mean_consistency' in r]
        fake_cons = [r['mean_consistency'] for r in fake_results if 'mean_consistency' in r]

        # Separability: how well consistency distinguishes real from fake
        if real_cons and fake_cons:
            from sklearn.metrics import roc_auc_score
            scores = real_cons + fake_cons
            labels = [0] * len(real_cons) + [1] * len(fake_cons)
            auc = roc_auc_score(labels, scores)
        else:
            auc = 0.5

        return {
            'real': {
                'n_videos': len(real_cons),
                'mean_consistency': float(np.mean(real_cons)) if real_cons else 0,
                'std_consistency': float(np.std(real_cons)) if real_cons else 0,
            },
            'fake': {
                'n_videos': len(fake_cons),
                'mean_consistency': float(np.mean(fake_cons)) if fake_cons else 0,
                'std_consistency': float(np.std(fake_cons)) if fake_cons else 0,
            },
            'consistency_auc': auc,
        }


def plot_confidence_curve(result: Dict, save_path: Optional[str] = None):
    '''Plot frame-by-frame confidence curve.

    Args:
        result: output from analyze_clip()
        save_path: if provided, save PNG to this path
    '''
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    confidences = result['fake_confidences']
    T = len(confidences)
    frames = list(range(T))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # Confidence curve
    ax1.plot(frames, confidences, 'b-o', linewidth=2, markersize=8)
    ax1.axhline(y=0.5, color='r', linestyle='--', alpha=0.5, label='Decision boundary')
    ax1.fill_between(frames, 0, confidences, alpha=0.2)
    ax1.set_xlabel('Frame')
    ax1.set_ylabel('Fake Probability')
    ax1.set_title('Frame-by-Frame Confidence')
    ax1.set_ylim(0, 1)
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Bar chart with metrics
    metrics = {
        'Variance': result['variance'],
        'Max Jump': result['max_jump'],
        'Trend': result['trend'],
        'Consistency': result['consistency_score'],
        'Pred Flips': result['prediction_flips'],
    }
    colors = ['#2ecc71' if v > 0 else '#e74c3c' for v in metrics.values()
              if isinstance(v, (int, float))]
    bars = ax2.bar(list(metrics.keys()), list(metrics.values()), color=colors)
    ax2.set_title('Consistency Metrics')
    ax2.tick_params(axis='x', rotation=30)
    ax2.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


if __name__ == '__main__':
    # Quick test
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    from src.models.backbone import DeepfakeDetector
    from src.models.temporal import TemporalDetector

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device:', device)

    # Load models
    backbone = DeepfakeDetector(pretrained=False, num_classes=2)
    ckpt = torch.load('checkpoints/best.pt', map_location=device, weights_only=True)
    backbone.load_state_dict(ckpt['model_state_dict'], strict=False)
    backbone.to(device).eval()

    temporal_model = TemporalDetector(
        backbone=DeepfakeDetector(pretrained=False, num_classes=2),
        feature_dim=576, hidden_dim=128, freeze_backbone=True,
    ).to(device)
    t_ckpt = torch.load('checkpoints/temporal/best.pt', map_location=device, weights_only=True)
    temporal_model.load_state_dict(t_ckpt['model_state_dict'])
    temporal_model.eval()

    # Test with a dummy clip
    analyzer = TemporalConsistencyAnalyzer(temporal_model, device, use_temporal=True)
    dummy = torch.randn(8, 3, 224, 224)
    result = analyzer.analyze_clip(dummy)
    print('Consistency:', {k: v for k, v in result.items()
          if k not in ('frame_probs', 'fake_confidences')})

    # Real test: load actual clip
    from src.data.clip_dataset import VideoClipDataset
    ds = VideoClipDataset(
        data_root='data/processed',
        mapping_path='data/processed/video_frames.json',
        split='val', val_videos_per_class=30, frames_per_clip=8,
    )
    clip, label = ds[0]
    result = analyzer.analyze_clip(clip)
    print('\\nReal clip (label=%d):' % label.item())
    print('  Confidences:', [round(c, 4) for c in result['fake_confidences']])
    print('  Consistency:', result['consistency_score'])
    print('  Variance:', result['variance'])

    clip2, label2 = ds[30]  # first fake clip
    result2 = analyzer.analyze_clip(clip2)
    print('\\nFake clip (label=%d):' % label2.item())
    print('  Confidences:', [round(c, 4) for c in result2['fake_confidences']])
    print('  Consistency:', result2['consistency_score'])
    print('  Variance:', result2['variance'])

    print('\\nTemporal consistency analyzer functional.')
