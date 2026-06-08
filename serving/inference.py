"""
Inference service for Counterfeit Guard.
Handles model loading, video frame extraction, and deepfake detection.
Uses PyTorch models + Grad-CAM for report generation.
"""
import sys
from pathlib import Path

# PyInstaller onedir: _MEIPASS = _internal/, project root = parent dir
import os as _ospath
if getattr(sys, "frozen", False):
    _mp = Path(sys._MEIPASS)
    PROJECT_ROOT = _mp  # onedir+COLLECT: data files are inside _internal/
else:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import io
import uuid
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from typing import Dict, Optional, Tuple, List
from dataclasses import dataclass, field

from src.models.backbone import DeepfakeDetector
from src.models.temporal import TemporalDetector
from src.explanation.report import ReportGenerator


@dataclass
class DetectionResult:
    """Structured detection result."""
    job_id: str
    filename: str
    verdict: str                # "REAL" or "FAKE"
    confidence: float           # 0.0-1.0
    real_prob: float
    fake_prob: float
    num_frames: int
    frame_probs: List[float] = field(default_factory=list)
    report_path: str = ""
    processing_time_ms: float = 0.0


class InferenceService:
    """Loads models and provides detection + report generation.

    Uses the best available checkpoint for each model type.
    Models are loaded once at startup and reused across requests.
    """

    def __init__(self, device: str = "auto"):
        self._device = self._resolve_device(device)
        self._frame_model: Optional[DeepfakeDetector] = None
        self._temporal_model: Optional[TemporalDetector] = None
        self._report_generator: Optional[ReportGenerator] = None
        self._loaded = False
        self._history: list = []  # stores recent DetectionResult objects

        self.project_root = PROJECT_ROOT
        self.checkpoints_dir = PROJECT_ROOT / "checkpoints"
        self.reports_dir = PROJECT_ROOT / "serving" / "reports"
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    # ---------- device ----------

    @staticmethod
    def _resolve_device(device: str) -> torch.device:
        if device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device)

    # ---------- load / unload ----------

    def load(self) -> None:
        """Load all models into memory."""
        if self._loaded:
            return

        print(f"[InferenceService] Loading models on {self._device}...")

        # Frame model
        self._frame_model = DeepfakeDetector(pretrained=False, num_classes=2)
        ckpt_path = self.checkpoints_dir / "best.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Frame checkpoint not found: {ckpt_path}")
        ckpt = torch.load(str(ckpt_path), map_location=self._device, weights_only=True)
        self._frame_model.load_state_dict(ckpt["model_state_dict"], strict=False)
        self._frame_model.to(self._device).eval()
        print(f"  Frame model loaded (AUC={ckpt.get('best_auc', 'N/A')})")

        # Temporal model
        temporal_ckpt = self.checkpoints_dir / "temporal" / "best.pt"
        if temporal_ckpt.exists():
            backbone = DeepfakeDetector(pretrained=False, num_classes=2)
            self._temporal_model = TemporalDetector(
                backbone=backbone, feature_dim=576, hidden_dim=128,
                freeze_backbone=True,
            ).to(self._device)
            t_ckpt = torch.load(str(temporal_ckpt), map_location=self._device,
                                weights_only=True)
            self._temporal_model.load_state_dict(t_ckpt["model_state_dict"])
            self._temporal_model.eval()
            print(f"  Temporal model loaded (AUC={t_ckpt.get('best_auc', 'N/A')})")
        else:
            print("  Temporal model: not found, using frame-only mode")

        # Report generator
        self._report_generator = ReportGenerator(
            frame_model=self._frame_model,
            temporal_model=self._temporal_model,
            device=self._device,
            output_dir=str(self.reports_dir),
        )
        print("  Report generator ready")

        self._loaded = True
        print(f"[InferenceService] Ready. Device: {self._device}")

    def unload(self) -> None:
        """Free GPU memory."""
        self._frame_model = None
        self._temporal_model = None
        self._report_generator = None
        self._loaded = False
        if self._device.type == "cuda":
            torch.cuda.empty_cache()

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    # ---------- core detection ----------

    def detect_video(
        self,
        video_path: str,
        num_frames: int = 16,
        generate_report: bool = True,
    ) -> DetectionResult:
        """Run deepfake detection on a video file.

        Args:
            video_path: path to video file
            num_frames: number of evenly-spaced frames to sample
            generate_report: whether to produce an HTML report

        Returns:
            DetectionResult with verdict, confidence, and report path
        """
        import time
        t0 = time.perf_counter()

        if not self._loaded:
            self.load()

        filename = Path(video_path).name
        job_id = uuid.uuid4().hex[:12]

        # Extract frames
        frames = self._extract_frames(video_path, num_frames)
        if not frames:
            raise ValueError(f"No frames extracted from {video_path}")

        # Run frame-level inference
        frame_probs = self._predict_frames(frames)

        # Compute aggregate result
        mean_fake_prob = float(np.mean(frame_probs))
        if mean_fake_prob > 0.5:
            verdict = "FAKE"
            confidence = mean_fake_prob
        else:
            verdict = "REAL"
            confidence = 1.0 - mean_fake_prob

        # Generate report
        report_path = ""
        if generate_report and self._report_generator:
            try:
                # Use middle frame for Grad-CAM
                mid_idx = len(frames) // 2
                mid_frame = cv2.resize(frames[mid_idx], (224, 224))
                report_path = self._report_generator.generate_frame_report(
                    image=mid_frame,
                    source_label=filename,
                    save=True,
                )
            except Exception as e:
                print(f"  [WARN] Report generation failed: {e}")

        elapsed = (time.perf_counter() - t0) * 1000

        result = DetectionResult(
            job_id=job_id,
            filename=filename,
            verdict=verdict,
            confidence=confidence,
            real_prob=float(1.0 - mean_fake_prob),
            fake_prob=mean_fake_prob,
            num_frames=len(frames),
            frame_probs=frame_probs,
            report_path=report_path,
            processing_time_ms=elapsed,
        )
        self._history.append(result)
        if len(self._history) > 100:
            self._history = self._history[-100:]
        return result

    # ---------- frame extraction ----------

    def _extract_frames(
        self, video_path: str, num_frames: int = 16
    ) -> List[np.ndarray]:
        """Extract evenly-spaced frames from a video.

        Uses cv2.imdecode + np.fromfile for Chinese path support.
        Returns list of (H, W, 3) uint8 BGR images.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video file. It may be corrupted or in an unsupported codec.")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        # Sanity: OpenCV sometimes reports impossibly large frame counts for corrupted files
        if total_frames <= 0:
            cap.release()
            raise ValueError(f"Video contains no readable frames. The file may be corrupted.")
        if total_frames > 1000000:
            cap.release()
            raise ValueError(f"Video reports {total_frames} frames, likely corrupted.")

        # Guard against invalid num_frames
        effective_frames = max(1, min(num_frames, total_frames))

        # Select frame indices
        if total_frames <= effective_frames:
            indices = list(range(total_frames))
        else:
            step = total_frames / effective_frames
            indices = [int(i * step) for i in range(effective_frames)]

        frames = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret and frame is not None:
                # Skip frames that are all black or all white (corruption indicators)
                if frame.size > 0 and frame.mean() > 1 and frame.mean() < 254:
                    frames.append(frame)

        cap.release()
        if not frames:
            raise ValueError("No valid frames extracted. The video may be corrupted or unreadable.")
        return frames

    # ---------- inference ----------

    def _predict_frames(self, frames: List[np.ndarray]) -> List[float]:
        """Run frame model on a list of BGR images.

        Returns list of fake-class probabilities (0.0-1.0).
        """
        if not frames:
            return []

        # Preprocess all frames into a batch
        batch = []
        for img in frames:
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img_rgb = cv2.resize(img_rgb, (224, 224))
            t = img_rgb.astype(np.float32).transpose(2, 0, 1) / 255.0
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
            t = (t - mean) / std
            batch.append(t)

        tensor = torch.from_numpy(np.stack(batch)).to(self._device)

        # Inference
        with torch.no_grad():
            with torch.amp.autocast(str(self._device)):
                logits = self._frame_model(tensor)
            probs = F.softmax(logits, dim=1)

        return probs[:, 1].cpu().tolist()


    def get_history(self, limit: int = 50) -> list:
        """Return recent detection history, newest first."""
        results = []
        for r in reversed(self._history):
            results.append({
                "job_id": r.job_id,
                "filename": r.filename,
                "verdict": r.verdict,
                "confidence": r.confidence,
                "real_prob": r.real_prob,
                "fake_prob": r.fake_prob,
                "num_frames": r.num_frames,
                "report_path": r.report_path,
                "processing_time_ms": r.processing_time_ms,
            })
            if len(results) >= limit:
                break
        return results

# ---------- singleton ----------'

_service: Optional[InferenceService] = None


def get_service(device: str = "auto") -> InferenceService:
    """Get or create the global InferenceService singleton."""
    global _service
    if _service is None:
        _service = InferenceService(device=device)
        _service.load()
    return _service
