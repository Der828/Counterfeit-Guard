'''
End-to-end deepfake detection CLI tool.

Usage:
    python scripts/infer.py --input video.mp4 [--output report.html]

Workflow:
    1. Extract frames from video
    2. Detect and crop faces (Haar cascade)
    3. Run frame-level MobileNetV3-Small inference
    4. Run temporal LSTM inference on clips
    5. Generate Grad-CAM heatmaps
    6. Compute temporal consistency metrics
    7. Produce self-contained HTML report
'''
import argparse
import sys
import time
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.backbone import DeepfakeDetector
from src.models.temporal import TemporalDetector
from src.explanation.heatmap import GradCAM, prepare_input
from src.explanation.temporal_curve import TemporalConsistencyAnalyzer
from src.explanation.report import ReportGenerator


def parse_args():
    p = argparse.ArgumentParser(
        description='Counterfeit Guard — Deepfake Detection CLI')
    p.add_argument('--input', '-i', required=True,
                   help='Path to input video file')
    p.add_argument('--output', '-o', default=None,
                   help='Output HTML report path (default: reports/<video_name>.html)')
    p.add_argument('--frames', '-n', type=int, default=24,
                   help='Number of frames to sample (default: 24)')
    p.add_argument('--clip-size', '-t', type=int, default=8,
                   help='Frames per temporal clip (default: 8)')
    p.add_argument('--device', '-d', default='cuda',
                   help='Device: cuda or cpu (default: cuda)')
    p.add_argument('--no-temporal', action='store_true',
                   help='Skip temporal analysis')
    p.add_argument('--no-heatmap', action='store_true',
                   help='Skip Grad-CAM heatmap')
    return p.parse_args()


class VideoProcessor:
    '''Extract and preprocess frames from a video file.'''

    def __init__(self, input_size: int = 224):
        self.input_size = input_size
        # Haar cascade face detector (always available)
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_detector = cv2.CascadeClassifier(cascade_path)

    def extract_faces(self, video_path: str, n_frames: int = 24
                      ) -> tuple:
        '''Extract face ROIs from evenly sampled frames.

        Returns:
            (faces_bgr, faces_tensor, timestamps)
            faces_bgr: list of (224,224,3) uint8 BGR arrays (may be fewer than n_frames)
            faces_tensor: (N, 3, 224, 224) float32 normalized tensor
            timestamps: list of frame indices
        '''
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError('Cannot open video: %s' % video_path)

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        duration = total_frames / fps if fps > 0 else 0

        # Evenly sample frames
        if total_frames <= n_frames:
            sample_indices = list(range(total_frames))
        else:
            step = total_frames / n_frames
            sample_indices = [int(i * step) for i in range(n_frames)]

        faces_bgr = []
        faces_tensor = []
        timestamps = []

        for idx in sample_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                continue

            # Face detection
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            detections = self.face_detector.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5,
                minSize=(60, 60), flags=cv2.CASCADE_SCALE_IMAGE
            )

            if len(detections) == 0:
                # No face: use center crop of full frame
                h, w = frame.shape[:2]
                cx, cy = w // 2, h // 2
                sz = min(w, h) // 2
                face = frame[cy-sz:cy+sz, cx-sz:cx+sz]
                if face.size == 0:
                    face = frame
            else:
                # Take largest detected face
                x, y, w_face, h_face = max(detections, key=lambda r: r[2]*r[3])
                # Add margin
                mx, my = int(w_face * 0.2), int(h_face * 0.2)
                x1 = max(0, x - mx)
                y1 = max(0, y - my)
                x2 = min(frame.shape[1], x + w_face + mx)
                y2 = min(frame.shape[0], y + h_face + my)
                face = frame[y1:y2, x1:x2]

            face = cv2.resize(face, (self.input_size, self.input_size))

            # Tensor: RGB, normalize
            face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            t = torch.from_numpy(face_rgb).permute(2, 0, 1).float() / 255.0
            mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
            t = (t - mean) / std

            faces_bgr.append(face)
            faces_tensor.append(t)
            timestamps.append(idx)

        cap.release()

        if not faces_bgr:
            raise RuntimeError('No faces extracted from video')

        faces_tensor = torch.stack(faces_tensor, dim=0)  # (N, 3, 224, 224)
        return faces_bgr, faces_tensor, timestamps, duration


def run_inference(args):
    '''Main inference pipeline.'''
    start_time = time.time()

    # ── 1. Setup ────────────────────────────────────────────
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print('Device: %s' % device)
    print('Loading models...')

    # Frame-level model
    frame_model = DeepfakeDetector(pretrained=False, num_classes=2, backbone_name='mobilenet_v2')
    ckpt = torch.load(
        str(PROJECT_ROOT / 'checkpoints/best.pt'),
        map_location=device, weights_only=True
    )
    frame_model.load_state_dict(ckpt['model_state_dict'], strict=False)
    frame_model.to(device).eval()

    # Temporal model
    temporal_model = None
    if not args.no_temporal:
        temporal_model = TemporalDetector(
            backbone=DeepfakeDetector(pretrained=False, num_classes=2, backbone_name='mobilenet_v2'),
            feature_dim=576, hidden_dim=128, freeze_backbone=True,
        ).to(device)
        t_ckpt = torch.load(
            str(PROJECT_ROOT / 'checkpoints/temporal/best.pt'),
            map_location=device, weights_only=True
        )
        temporal_model.load_state_dict(t_ckpt['model_state_dict'])
        temporal_model.eval()

    # Report generator
    output_dir = str(PROJECT_ROOT / 'reports')
    reporter = ReportGenerator(
        frame_model=frame_model,
        temporal_model=temporal_model,
        device=device,
        output_dir=output_dir,
    )

    # ── 2. Video processing ─────────────────────────────────
    input_path = Path(args.input)
    if not input_path.exists():
        print('ERROR: Input file not found: %s' % args.input)
        return

    print('Processing: %s' % input_path.name)
    processor = VideoProcessor(input_size=224)
    faces_bgr, faces_tensor, timestamps, duration = processor.extract_faces(
        str(input_path), n_frames=args.frames
    )
    n_faces = len(faces_bgr)
    print('  Extracted %d faces from %d frames (%.1fs video)' %
          (n_faces, args.frames, duration))

    # ── 3. Frame-level inference ────────────────────────────
    print('Running frame-level inference...')
    frame_probs = []
    with torch.no_grad():
        for i in range(0, n_faces, 16):  # batch
            batch = faces_tensor[i:i+16].to(device)
            with torch.amp.autocast('cuda'):
                logits = frame_model(batch)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            frame_probs.append(probs)
    frame_probs = np.concatenate(frame_probs, axis=0)  # (N, 2)

    fake_probs = frame_probs[:, 1]
    mean_fake = float(fake_probs.mean())
    pred_class = 1 if mean_fake > 0.5 else 0
    pred_label = 'FAKE' if pred_class == 1 else 'REAL'
    print('  Frame-level: %s (mean fake prob = %.4f)' % (pred_label, mean_fake))

    # ── 4. Temporal inference ───────────────────────────────
    temporal_result = None
    if temporal_model and n_faces >= args.clip_size:
        print('Running temporal inference...')
        # Create clips: sliding windows over extracted faces
        clips = []
        clip_indices = []
        for start in range(0, n_faces - args.clip_size + 1, args.clip_size // 2):
            clip_t = faces_tensor[start:start + args.clip_size]  # (T, C, H, W)
            clips.append(clip_t)
            clip_indices.append((start, start + args.clip_size))

        if clips:
            clips_batch = torch.stack(clips, dim=0).to(device)  # (C, T, C, H, W) wait — B, T, C, H, W
            # Actually, clips is a list of (T,C,H,W) tensors, need to stack to (B,T,C,H,W)
            clips_batch = torch.stack(clips, dim=0).to(device)

            with torch.no_grad():
                with torch.amp.autocast('cuda'):
                    t_logits = temporal_model(clips_batch)
                t_probs = torch.softmax(t_logits, dim=1).cpu().numpy()

            t_fake_probs = t_probs[:, 1]
            t_mean_fake = float(t_fake_probs.mean())
            t_pred = 'FAKE' if t_mean_fake > 0.5 else 'REAL'
            print('  Temporal: %s (mean fake prob = %.4f, %d clips)' %
                  (t_pred, t_mean_fake, len(clips)))
            temporal_result = {
                'mean_fake_prob': t_mean_fake,
                'prediction': t_pred,
                'n_clips': len(clips),
                'clip_probs': t_fake_probs.tolist(),
            }

    # ── 5. Grad-CAM on key frame ────────────────────────────
    heatmap_overlay = None
    if not args.no_heatmap:
        print('Generating Grad-CAM heatmap...')
        # Use the frame with highest fake probability
        key_idx = int(np.argmax(fake_probs))
        key_frame_bgr = faces_bgr[key_idx]
        key_tensor = faces_tensor[key_idx:key_idx+1].to(device)

        gradcam = GradCAM(frame_model, target_layer_name='features.12')
        heatmap_overlay = gradcam.generate_overlay(
            key_frame_bgr, key_tensor, target_class=1, alpha=0.5
        )

    # ── 6. Consistency analysis ─────────────────────────────
    consistency = None
    if temporal_model and n_faces >= args.clip_size:
        analyzer = TemporalConsistencyAnalyzer(
            temporal_model, device, use_temporal=True
        )
        # Use faces_tensor as a clip (take middle clip_size frames)
        mid_start = max(0, (n_faces - args.clip_size) // 2)
        mid_clip = faces_tensor[mid_start:mid_start + args.clip_size]
        consistency = analyzer.analyze_clip(mid_clip)

    # ── 7. Build custom report ──────────────────────────────
    print('Generating report...')
    html = _build_video_report(
        video_name=input_path.name,
        duration=duration,
        n_faces=n_faces,
        n_frames=args.frames,
        pred_label=pred_label,
        mean_fake=mean_fake,
        frame_probs=frame_probs,
        timestamps=timestamps,
        temporal_result=temporal_result,
        heatmap_overlay=heatmap_overlay,
        key_frame_bgr=faces_bgr[int(np.argmax(fake_probs))],
        consistency=consistency,
        elapsed=time.time() - start_time,
    )

    # ── 8. Save ─────────────────────────────────────────────
    if args.output:
        out_path = Path(args.output)
    else:
        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        out_path = PROJECT_ROOT / 'reports' / ('report_%s_%s.html' %
                    (input_path.stem, ts))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding='utf-8')

    print()
    print('=' * 55)
    print('Report saved: %s' % out_path)
    print('Verdict: %s (%.1f%% confidence)' %
          (pred_label, max(mean_fake, 1-mean_fake) * 100))
    print('Time: %.1fs' % (time.time() - start_time))
    print('=' * 55)


def _build_video_report(
    video_name, duration, n_faces, n_frames, pred_label, mean_fake,
    frame_probs, timestamps, temporal_result, heatmap_overlay,
    key_frame_bgr, consistency, elapsed,
) -> str:
    '''Build a custom HTML report for video analysis.'''
    import base64
    import io as _io
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    color = '#e74c3c' if pred_label == 'FAKE' else '#2ecc71'
    confidence = mean_fake if pred_label == 'FAKE' else 1.0 - mean_fake

    # Encode images
    def img_to_b64(img):
        _, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return base64.b64encode(buf).decode('utf-8')

    key_b64 = img_to_b64(key_frame_bgr)
    heatmap_b64 = img_to_b64(heatmap_overlay) if heatmap_overlay is not None else ''

    # Confidence curve chart
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.5))

    # Frame-by-frame
    fake_probs_arr = frame_probs[:, 1]
    T = len(fake_probs_arr)
    colors_pts = ['#e74c3c' if p > 0.5 else '#2ecc71' for p in fake_probs_arr]
    ax1.bar(range(T), fake_probs_arr, color=colors_pts, alpha=0.7, width=0.8)
    ax1.axhline(y=0.5, color='#7f8c8d', linestyle='--', alpha=0.5, linewidth=1)
    ax1.axhline(y=mean_fake, color=color, linestyle='-', alpha=0.8, linewidth=2,
                label='Mean: %.3f' % mean_fake)
    ax1.set_xlabel('Frame')
    ax1.set_ylabel('Fake Probability')
    ax1.set_title('Frame-by-Frame Predictions')
    ax1.set_ylim(0, 1)
    ax1.legend(fontsize=9)

    # Real vs Fake pie
    n_real = int((fake_probs_arr < 0.5).sum())
    n_fake_pred = int((fake_probs_arr >= 0.5).sum())
    ax2.pie([n_real, n_fake_pred], labels=['Real (%d)' % n_real, 'Fake (%d)' % n_fake_pred],
            colors=['#2ecc71', '#e74c3c'], autopct='%1.1f%%', startangle=90)
    ax2.set_title('Frame Classification')

    plt.tight_layout()
    buf = _io.BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    plt.close()
    buf.seek(0)
    chart_b64 = base64.b64encode(buf.read()).decode('utf-8')

    # Temporal section
    temporal_html = ''
    if temporal_result:
        temporal_html = f'''
    <div class="section">
      <h2>Temporal Analysis</h2>
      <div class="metric-grid">
        <div class="metric"><span class="value" style="color:{color}">{temporal_result['prediction']}</span><span class="label">Temporal Verdict</span></div>
        <div class="metric"><span class="value">{temporal_result['mean_fake_prob']:.4f}</span><span class="label">Mean Fake Prob</span></div>
        <div class="metric"><span class="value">{temporal_result['n_clips']}</span><span class="label">Clips Analyzed</span></div>
      </div>
    </div>'''

    # Consistency section
    consistency_html = ''
    if consistency:
        rows = ''
        for name, key, hint in [
            ('Variance', 'variance', 'Lower = more consistent'),
            ('Max Jump', 'max_jump', 'Max frame-to-frame change'),
            ('Trend', 'trend', '+ = rising fake confidence'),
            ('Flips', 'prediction_flips', 'Class changes'),
            ('Consistency', 'consistency_score', '1.0 = perfect'),
        ]:
            val = consistency[key]
            if isinstance(val, float):
                val_str = '%.6f' % val if abs(val) < 0.01 else '%.4f' % val
            else:
                val_str = str(val)
            rows += '<tr><td>%s</td><td><strong>%s</strong></td><td>%s</td></tr>\n' % (name, val_str, hint)

        consistency_html = f'''
    <div class="section">
      <h2>Temporal Consistency</h2>
      <table>
        <thead><tr><th>Metric</th><th>Value</th><th>Interpretation</th></tr></thead>
        <tbody>{rows}</tbody>
      </table>
    </div>'''

    # Heatmap section
    heatmap_html = ''
    if heatmap_overlay is not None:
        heatmap_html = f'''
    <div class="section">
      <h2>Grad-CAM Heatmap (Key Frame)</h2>
      <div class="images">
        <div><p class="img-label">Original Frame</p>
          <img src="data:image/jpeg;base64,{key_b64}" alt="Key frame"></div>
        <div><p class="img-label">Grad-CAM (fake class)</p>
          <img src="data:image/jpeg;base64,{heatmap_b64}" alt="Grad-CAM"></div>
      </div>
    </div>'''

    return f'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Counterfeit Guard — {video_name}</title>
<style>
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
         background: #f5f6fa; color: #2c3e50; padding: 24px; }}
  .container {{ max-width: 960px; margin: 0 auto; }}
  .header {{ background: white; border-radius: 12px; padding: 32px; margin-bottom: 24px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.08); }}
  .verdict {{ font-size: 42px; font-weight: 700; color: {color}; margin-bottom: 8px; }}
  .subtitle {{ font-size: 16px; color: #7f8c8d; }}
  .section {{ background: white; border-radius: 12px; padding: 24px; margin-bottom: 24px;
             box-shadow: 0 1px 3px rgba(0,0,0,0.08); }}
  .section h2 {{ font-size: 20px; margin-bottom: 16px; color: #2c3e50; border-bottom: 2px solid #ecf0f1; padding-bottom: 8px; }}
  .metric-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; }}
  .metric {{ text-align: center; padding: 12px; background: #f8f9fa; border-radius: 8px; }}
  .metric .value {{ font-size: 24px; font-weight: 700; display: block; }}
  .metric .label {{ font-size: 12px; color: #7f8c8d; margin-top: 4px; display: block; }}
  .images {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
  .images img {{ width: 100%; border-radius: 8px; }}
  .img-label {{ font-size: 12px; color: #7f8c8d; margin-bottom: 8px; }}
  .chart-container {{ text-align: center; }}
  .chart-container img {{ max-width: 100%; border-radius: 8px; }}
  table {{ width: 100%; border-collapse: collapse; }}
  th, td {{ text-align: left; padding: 10px 14px; border-bottom: 1px solid #ecf0f1; }}
  th {{ font-size: 13px; color: #7f8c8d; text-transform: uppercase; }}
  .meta {{ font-size: 13px; color: #95a5a6; margin-top: 24px; text-align: center; }}
</style>
</head>
<body>
<div class="container">

  <div class="header">
    <div class="verdict">{pred_label}</div>
    <div class="subtitle">
      Confidence: {confidence:.1%} &nbsp;|&nbsp;
      Video: {video_name} &nbsp;|&nbsp;
      Duration: {duration:.1f}s &nbsp;|&nbsp;
      Faces extracted: {n_faces}/{n_frames}
    </div>
  </div>

  <div class="section">
    <h2>Frame-by-Frame Analysis</h2>
    <div class="chart-container">
      <img src="data:image/png;base64,{chart_b64}" alt="Analysis chart">
    </div>
  </div>

  {temporal_html}
  {heatmap_html}
  {consistency_html}

  <div class="meta">
    Counterfeit Guard v1.0 &nbsp;·&nbsp;
    Generated {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} &nbsp;·&nbsp;
    Processing time: {elapsed:.1f}s
  </div>

</div>
</body>
</html>'''


if __name__ == '__main__':
    args = parse_args()
    run_inference(args)
