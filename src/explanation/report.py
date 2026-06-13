import sys as _sys
from pathlib import Path as _Path
_root = _Path(__file__).resolve().parent.parent.parent
if str(_root) not in _sys.path:
    _sys.path.insert(0, str(_root))

'''
Structured report generation for deepfake detection.

Generates self-contained HTML reports combining:
  - Prediction result (real/fake with confidence)
  - Grad-CAM heatmap overlay
  - Frame-by-frame confidence curve (for video clips)
  - Temporal consistency metrics
  - Summary analysis text

All images are embedded as base64 data URIs, making the HTML
fully self-contained and openable in any browser.
'''
import base64
import io
from pathlib import Path
from typing import Optional, Dict, List, Tuple
from datetime import datetime

import cv2
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

try:
    from .heatmap import GradCAM, prepare_input
    from .temporal_curve import TemporalConsistencyAnalyzer
except ImportError:
    from src.explanation.heatmap import GradCAM, prepare_input
    from src.explanation.temporal_curve import TemporalConsistencyAnalyzer


class ReportGenerator:
    '''Generate structured HTML reports for deepfake detection.

    Args:
        frame_model: DeepfakeDetector for single-frame analysis
        temporal_model: TemporalDetector for video-clip analysis (optional)
        device: torch device
        output_dir: directory for saving reports
    '''

    def __init__(
        self,
        frame_model,
        temporal_model=None,
        device: torch.device = None,
        output_dir: str = './reports',
    ):
        self.frame_model = frame_model
        self.temporal_model = temporal_model
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Sub-analyzers
        self.gradcam = GradCAM(frame_model, target_layer_name='features.12')
        if temporal_model:
            self.consistency_analyzer = TemporalConsistencyAnalyzer(
                temporal_model, self.device, use_temporal=True
            )
        else:
            self.consistency_analyzer = None

    # ── Core generation ──────────────────────────────────────────

    def generate_frame_report(
        self,
        image: np.ndarray,
        source_label: str = 'Unknown',
        save: bool = True,
        pred_label: str = None,
        confidence: float = None,
        real_prob: float = None,
        fake_prob: float = None,
    ) -> str:
        '''Generate a report for a single image/frame.

        If pred_label is provided, uses it instead of running single-frame inference.
        This ensures the report verdict matches the multi-frame aggregated result.
        '''
        self.frame_model.eval()
        tensor = prepare_input(image).to(self.device)

        # Use provided results or run single-frame inference
        if pred_label is None:
            with torch.no_grad():
                with torch.amp.autocast('cuda'):
                    logits = self.frame_model(tensor)
                probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
            pred_class = int(probs.argmax())
            pred_label = 'FAKE' if pred_class == 1 else 'REAL'
            confidence = float(probs[pred_class])
            real_prob = float(probs[0])
            fake_prob = float(probs[1])
        else:
            pred_class = 1 if pred_label == 'FAKE' else 0

        # Grad-CAM for the predicted class
        heatmap_overlay = self.gradcam.generate_overlay(
            image, tensor, target_class=pred_class, alpha=0.5
        )

        # Also generate opposite class heatmap
        opposite_class = 1 - pred_class
        opposite_overlay = self.gradcam.generate_overlay(
            image, tensor, target_class=opposite_class, alpha=0.5
        )

        # Build HTML
        html = self._build_frame_html(
            source_label=source_label,
            pred_label=pred_label,
            confidence=confidence,
            real_prob=real_prob,
            fake_prob=fake_prob,
            heatmap_overlay=heatmap_overlay,
            opposite_overlay=opposite_overlay,
            original_image=image,
        )

        if save:
            ts = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = 'report_frame_%s_%s.html' % (pred_label.lower(), ts)
            path = self.output_dir / filename
            path.write_text(html, encoding='utf-8')
            return str(path)

        return html

    def generate_clip_report(
        self,
        clip: torch.Tensor,
        source_label: str = 'Unknown',
        save: bool = True,
    ) -> str:
        '''Generate a report for a video clip.

        Args:
            clip: (T, C, H, W) normalized tensor or (1, T, C, H, W)
            source_label: label for header
            save: save HTML to output_dir

        Returns:
            Path to saved HTML file
        '''
        self.frame_model.eval()

        # Handle 5D input
        if clip.dim() == 5:
            clip = clip.squeeze(0)
        T = clip.shape[0]
        clip = clip.to(self.device)

        # Frame-level predictions
        frame_probs = []
        with torch.no_grad():
            for t in range(T):
                with torch.amp.autocast('cuda'):
                    logits = self.frame_model(clip[t:t+1])
                probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
                frame_probs.append(probs)

        frame_fake_probs = [p[1] for p in frame_probs]
        video_fake_prob = float(np.mean(frame_fake_probs))
        pred_label = 'FAKE' if video_fake_prob > 0.5 else 'REAL'
        confidence = video_fake_prob if pred_label == 'FAKE' else 1.0 - video_fake_prob

        # Grad-CAM on the middle frame
        mid_t = T // 2
        mid_frame = clip[mid_t:mid_t+1]
        # Denormalize for display
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        display_frame = mid_frame.cpu() * std + mean
        display_frame = (display_frame.squeeze(0).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        display_frame_bgr = cv2.cvtColor(display_frame, cv2.COLOR_RGB2BGR)

        heatmap_overlay = self.gradcam.generate_overlay(
            display_frame_bgr, mid_frame, target_class=1, alpha=0.5
        )

        # Temporal consistency analysis
        if self.consistency_analyzer:
            consistency = self.consistency_analyzer.analyze_clip(clip)
        else:
            from .temporal_curve import TemporalConsistencyAnalyzer
            analyzer = TemporalConsistencyAnalyzer(
                self.frame_model, self.device, use_temporal=False
            )
            consistency = analyzer.analyze_clip(clip)

        # Confidence curve chart
        curve_b64 = self._plot_confidence_curve(frame_fake_probs, consistency)

        # Build HTML
        html = self._build_clip_html(
            source_label=source_label,
            pred_label=pred_label,
            confidence=confidence,
            video_fake_prob=video_fake_prob,
            frame_fake_probs=frame_fake_probs,
            heatmap_overlay=heatmap_overlay,
            mid_frame=display_frame_bgr,
            consistency=consistency,
            curve_b64=curve_b64,
        )

        if save:
            ts = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = 'report_clip_%s_%s.html' % (pred_label.lower(), ts)
            path = self.output_dir / filename
            path.write_text(html, encoding='utf-8')
            return str(path)

        return html

    # ── HTML builders ────────────────────────────────────────────

    def _build_frame_html(
        self, source_label, pred_label, confidence,
        real_prob, fake_prob, heatmap_overlay, opposite_overlay, original_image,
    ) -> str:
        pred_label_cn = '伪造' if pred_label == 'FAKE' else '真实'
        color = '#e74c3c' if pred_label == 'FAKE' else '#2ecc71'
        heatmap_b64 = self._image_to_base64(heatmap_overlay)
        opposite_b64 = self._image_to_base64(opposite_overlay)
        original_b64 = self._image_to_base64(original_image)

        return f'''<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>鉴伪检测报告 — {source_label}</title>
<style>
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
         background: #f5f6fa; color: #2c3e50; padding: 24px; }}
  .container {{ max-width: 900px; margin: 0 auto; }}
  .header {{ background: white; border-radius: 12px; padding: 32px; margin-bottom: 24px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.08); }}
  .verdict {{ font-size: 36px; font-weight: 700; color: {color}; margin-bottom: 8px; }}
  .confidence {{ font-size: 18px; color: #7f8c8d; }}
  .bar-container {{ margin: 16px 0; }}
  .bar-label {{ display: flex; justify-content: space-between; font-size: 14px; margin-bottom: 4px; }}
  .bar-track {{ height: 8px; background: #ecf0f1; border-radius: 4px; overflow: hidden; }}
  .bar-fill {{ height: 100%; border-radius: 4px; transition: width 0.5s; }}
  .section {{ background: white; border-radius: 12px; padding: 24px; margin-bottom: 24px;
             box-shadow: 0 1px 3px rgba(0,0,0,0.08); }}
  .section h2 {{ font-size: 20px; margin-bottom: 16px; color: #2c3e50; }}
  .images {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
  .images img {{ width: 100%; border-radius: 8px; }}
  .images.full {{ grid-template-columns: 1fr; }}
  .meta {{ font-size: 13px; color: #95a5a6; margin-top: 24px; text-align: center; }}
</style>
</head>
<body>
<div class="container">

  <div class="header">
    <div class="verdict">{pred_label_cn}</div>
    <div class="confidence">置信度：{confidence:.1%}  |  文件：{source_label}</div>
    <div class="bar-container">
      <div class="bar-label"><span>真实</span><span>{real_prob:.1%}</span></div>
      <div class="bar-track"><div class="bar-fill" style="width:{real_prob*100}%;background:#2ecc71;"></div></div>
    </div>
    <div class="bar-container">
      <div class="bar-label"><span>伪造</span><span>{fake_prob:.1%}</span></div>
      <div class="bar-track"><div class="bar-fill" style="width:{fake_prob*100}%;background:#e74c3c;"></div></div>
    </div>
  </div>

  <div class="section">
    <h2>Grad-CAM 热力图</h2>
    <div class="images">
      <div><p style="font-size:12px;color:#7f8c8d;margin-bottom:8px;">判定类别（{pred_label_cn}）</p>
        <img src="data:image/jpeg;base64,{heatmap_b64}" alt="Grad-CAM {pred_label}"></div>
      <div><p style="font-size:12px;color:#7f8c8d;margin-bottom:8px;">相反类别</p>
        <img src="data:image/jpeg;base64,{opposite_b64}" alt="Grad-CAM opposite"></div>
    </div>
  </div>

  <div class="meta">
    由鉴伪卫士生成  ·  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
  </div>

</div>
</body>
</html>'''

    def _build_clip_html(
        self, source_label, pred_label, confidence,
        video_fake_prob, frame_fake_probs, heatmap_overlay,
        mid_frame, consistency, curve_b64,
    ) -> str:
        pred_label_cn = '伪造' if pred_label == 'FAKE' else '真实'
        color = '#e74c3c' if pred_label == 'FAKE' else '#2ecc71'
        heatmap_b64 = self._image_to_base64(heatmap_overlay)
        mid_b64 = self._image_to_base64(mid_frame)

        # Consistency metrics table
        metrics_rows = ''
        metric_items = [
            ('方差', '%.6f' % consistency['variance'],
             '越低越一致'),
            ('最大跳变', '%.4f' % consistency['max_jump'],
             '帧间最大变化'),
            ('趋势', '%+.4f' % consistency['trend'],
             '正值 = 伪造置信度上升'),
            ('判定翻转', '%d' % consistency['prediction_flips'],
             '跨帧类别变化次数'),
            ('一致性分数', '%.4f' % consistency['consistency_score'],
             '1.0 = 完全一致'),
        ]
        for name, value, hint in metric_items:
            metrics_rows += f'''
            <tr>
              <td>{name}</td>
              <td><strong>{value}</strong></td>
              <td style="color:#95a5a6;font-size:12px;">{hint}</td>
            </tr>'''

        return f'''<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>鉴伪检测报告 — {source_label}</title>
<style>
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
         background: #f5f6fa; color: #2c3e50; padding: 24px; }}
  .container {{ max-width: 960px; margin: 0 auto; }}
  .header {{ background: white; border-radius: 12px; padding: 32px; margin-bottom: 24px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.08); }}
  .verdict {{ font-size: 36px; font-weight: 700; color: {color}; margin-bottom: 8px; }}
  .confidence {{ font-size: 18px; color: #7f8c8d; }}
  .section {{ background: white; border-radius: 12px; padding: 24px; margin-bottom: 24px;
             box-shadow: 0 1px 3px rgba(0,0,0,0.08); }}
  .section h2 {{ font-size: 20px; margin-bottom: 16px; color: #2c3e50; }}
  .images {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
  .images img {{ width: 100%; border-radius: 8px; }}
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
    <div class="verdict">{pred_label_cn}</div>
    <div class="confidence">视频置信度：{confidence:.1%}  |  文件：{source_label}</div>
    <div style="margin-top:12px;font-size:14px;color:#7f8c8d;">
      分析 {len(frame_fake_probs)} 帧  ·  平均伪造概率：{video_fake_prob:.4f}
    </div>
  </div>

  <div class="section">
    <h2>逐帧置信度曲线</h2>
    <div class="chart-container">
      <img src="data:image/png;base64,{curve_b64}" alt="Confidence curve">
    </div>
  </div>

  <div class="section">
    <h2>Grad-CAM 热力图（中间帧）</h2>
    <div class="images">
      <div><p style="font-size:12px;color:#7f8c8d;margin-bottom:8px;">原始帧</p>
        <img src="data:image/jpeg;base64,{mid_b64}" alt="Middle frame"></div>
      <div><p style="font-size:12px;color:#7f8c8d;margin-bottom:8px;">Grad-CAM 叠加（伪造类）</p>
        <img src="data:image/jpeg;base64,{heatmap_b64}" alt="Grad-CAM"></div>
    </div>
  </div>

  <div class="section">
    <h2>时序一致性指标</h2>
    <table>
      <thead><tr><th>指标</th><th>数值</th><th>说明</th></tr></thead>
      <tbody>{metrics_rows}</tbody>
    </table>
  </div>

  <div class="meta">
    由鉴伪卫士生成  ·  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
  </div>

</div>
</body>
</html>'''

    # ── Helpers ──────────────────────────────────────────────────

    def _image_to_base64(self, image: np.ndarray) -> str:
        '''Convert numpy BGR image to base64 JPEG string.'''
        if image.shape[2] == 3:
            _, buf = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 85])
        else:
            _, buf = cv2.imencode('.png', image)
        return base64.b64encode(buf).decode('utf-8')

    def _plot_confidence_curve(
        self, confidences: List[float], consistency: Dict
    ) -> str:
        '''Generate confidence curve chart as base64 PNG.'''
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

        T = len(confidences)
        frames = list(range(T))

        # Confidence curve
        ax1.plot(frames, confidences, 'b-o', linewidth=2, markersize=8)
        ax1.axhline(y=0.5, color='r', linestyle='--', alpha=0.5, label='Decision')
        ax1.fill_between(frames, 0, confidences, alpha=0.15, color='blue')
        ax1.set_xlabel('帧')
        ax1.set_ylabel('伪造概率')
        ax1.set_title('逐帧置信度')
        ax1.set_ylim(0, 1)
        ax1.legend(['判定阈值'], fontsize=9, labels=['判定阈值'])
        ax1.grid(True, alpha=0.3)

        # Highlight regions
        for i in range(T):
            color = '#e74c3c' if confidences[i] > 0.5 else '#2ecc71'
            ax1.axvspan(i - 0.4, i + 0.4, alpha=0.08, color=color)

        # Metrics bar chart
        metric_names = ['方差', '最大跳变', '|趋势|', '一致性']
        metric_values = [
            consistency['variance'],
            consistency['max_jump'],
            abs(consistency['trend']),
            consistency['consistency_score'],
        ]
        colors = ['#e74c3c' if v > 0.5 else '#2ecc71' for v in metric_values]
        bars = ax2.bar(metric_names, metric_values, color=colors, alpha=0.7)
        ax2.set_title('一致性指标')
        ax2.set_ylim(0, max(1.0, max(metric_values) * 1.2))
        ax2.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()

        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
        plt.close()
        buf.seek(0)
        return base64.b64encode(buf.read()).decode('utf-8')


# ── Self-test ───────────────────────────────────────────────────

if __name__ == '__main__':
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

    from src.models.backbone import DeepfakeDetector
    from src.models.temporal import TemporalDetector
    from src.data.clip_dataset import VideoClipDataset

    device = torch.device('cuda')
    print('Device:', device)

    # Load models
    frame_model = DeepfakeDetector(pretrained=False, num_classes=2)
    ckpt = torch.load('checkpoints/best.pt', map_location=device, weights_only=True)
    frame_model.load_state_dict(ckpt['model_state_dict'], strict=False)
    frame_model.to(device).eval()

    temporal_model = TemporalDetector(
        backbone=DeepfakeDetector(pretrained=False, num_classes=2),
        feature_dim=576, hidden_dim=128, freeze_backbone=True,
    ).to(device)
    t_ckpt = torch.load('checkpoints/temporal/best.pt', map_location=device, weights_only=True)
    temporal_model.load_state_dict(t_ckpt['model_state_dict'])
    temporal_model.eval()

    generator = ReportGenerator(
        frame_model=frame_model,
        temporal_model=temporal_model,
        device=device,
        output_dir='./reports',
    )

    # Test 1: Single frame report
    print('\n[1] Generating frame report...')
    real_dir = Path('data/processed/real')
    img = cv2.imread(str(sorted(real_dir.glob('*.jpg'))[0]))
    path = generator.generate_frame_report(img, source_label='FF++_real_000000.jpg')
    print('  Saved:', path)

    # Test 2: Video clip report
    print('\n[2] Generating clip report...')
    ds = VideoClipDataset(
        data_root='data/processed',
        mapping_path='data/processed/video_frames.json',
        split='val', val_videos_per_class=30, frames_per_clip=8,
    )
    clip, label = ds[0]
    path2 = generator.generate_clip_report(clip, source_label='FF++_val_clip_real')
    print('  Saved:', path2)

    # Test 3: Fake clip
    clip_fake, label_fake = ds[30]
    path3 = generator.generate_clip_report(clip_fake, source_label='FF++_val_clip_fake')
    print('  Saved:', path3)

    print('\nReport generation functional.')
    print('Open the HTML files in a browser to view.')