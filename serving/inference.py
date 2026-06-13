"""
Inference service for Counterfeit Guard.
Handles model loading, video frame extraction, and deepfake detection.
Uses PyTorch models + Grad-CAM for report generation.

Note: heavy imports (torch, cv2, numpy, model classes) are lazy-loaded
inside methods to keep uvicorn startup fast. The C launcher opens splash.html
before Python even starts, so users see progress immediately.
"""
import sys
from pathlib import Path
import os as _ospath

if getattr(sys, "frozen", False):
    _mp = Path(sys._MEIPASS)
    PROJECT_ROOT = _mp
else:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import io
import uuid
from typing import Dict, Optional, Tuple, List
from dataclasses import dataclass, field


@dataclass
class DetectionResult:
    """Structured detection result."""
    job_id: str
    filename: str
    verdict: str
    confidence: float
    real_prob: float
    fake_prob: float
    num_frames: int
    frame_probs: List[float] = field(default_factory=list)
    report_path: str = ""
    processing_time_ms: float = 0.0


class InferenceService:
    """Loads models and provides detection + report generation."""

    def __init__(self, device: str = "auto"):
        import cv2
        import torch

        self._device = self._resolve_device(device, torch)
        self._frame_model = None
        self._temporal_model = None
        self._report_generator = None
        self._loaded = False
        self._history: list = []

        self.project_root = PROJECT_ROOT
        self.checkpoints_dir = PROJECT_ROOT / "checkpoints"
        self.reports_dir = PROJECT_ROOT / "serving" / "reports"
        self.reports_dir.mkdir(parents=True, exist_ok=True)

        self._face_detector = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

    @staticmethod
    def _resolve_device(device: str, torch):
        if device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device)

    # ---------- load / unload ----------

    def load(self) -> None:
        if self._loaded:
            return

        import torch
        import torch.nn.functional as F  # noqa: F401
        from src.models.backbone import DeepfakeDetector
        from src.models.temporal import TemporalDetector
        from src.explanation.report import ReportGenerator

        print(f"[InferenceService] Loading models on {self._device}...")

        self._frame_model = DeepfakeDetector(
            pretrained=False, num_classes=2, backbone_name="mobilenet_v2"
        )
        ckpt_path = self.checkpoints_dir / "best.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Frame checkpoint not found: {ckpt_path}")
        ckpt = torch.load(str(ckpt_path), map_location=self._device, weights_only=True)
        self._frame_model.load_state_dict(ckpt["model_state_dict"], strict=False)
        self._frame_model.to(self._device).eval()
        print(f"  Frame model loaded (AUC={ckpt.get('best_auc', 'N/A')})")

        temporal_ckpt = self.checkpoints_dir / "temporal" / "best.pt"
        if temporal_ckpt.exists():
            backbone = DeepfakeDetector(
                pretrained=False, num_classes=2, backbone_name="mobilenet_v2"
            )
            self._temporal_model = TemporalDetector(
                backbone=backbone, feature_dim=576, hidden_dim=128,
                freeze_backbone=True,
            ).to(self._device)
            t_ckpt = torch.load(
                str(temporal_ckpt), map_location=self._device, weights_only=True
            )
            self._temporal_model.load_state_dict(t_ckpt["model_state_dict"])
            self._temporal_model.eval()
            print(f"  Temporal model loaded (AUC={t_ckpt.get('best_auc', 'N/A')})")
        else:
            print("  Temporal model: not found, using frame-only mode")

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
        self._frame_model = None
        self._temporal_model = None
        self._report_generator = None
        self._loaded = False
        import torch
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
        import time
        t0 = time.perf_counter()

        if not self._loaded:
            self.load()

        filename = Path(video_path).name
        job_id = uuid.uuid4().hex[:12]

        frames = self._extract_frames(video_path, num_frames)
        if not frames:
            raise ValueError(f"No frames extracted from {video_path}")

        frame_probs = self._predict_frames(frames)

        import numpy as np
        mean_fake_prob = float(np.mean(frame_probs))
        if mean_fake_prob > 0.5:
            verdict = "FAKE"
            confidence = mean_fake_prob
        else:
            verdict = "REAL"
            confidence = 1.0 - mean_fake_prob

        report_path = ""
        if generate_report and self._report_generator:
            try:
                import cv2
                mid_idx = len(frames) // 2
                mid_frame = cv2.resize(frames[mid_idx], (224, 224))
                report_path = self._report_generator.generate_frame_report(
                    image=mid_frame,
                    source_label=filename,
                    save=True,
                    pred_label=verdict,
                    confidence=confidence,
                    real_prob=float(1.0 - mean_fake_prob),
                    fake_prob=mean_fake_prob,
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
    ) -> List:
        import cv2
        import numpy as np

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(
                "Cannot open video file. It may be corrupted or in an unsupported codec."
            )

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            cap.release()
            raise ValueError("Video contains no readable frames. The file may be corrupted.")
        if total_frames > 1000000:
            cap.release()
            raise ValueError(f"Video reports {total_frames} frames, likely corrupted.")

        effective_frames = max(1, min(num_frames, total_frames))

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
                if frame.size > 0 and frame.mean() > 1 and frame.mean() < 254:
                    frames.append(frame)

        cap.release()
        if not frames:
            raise ValueError("No valid frames extracted. The video may be corrupted or unreadable.")
        return frames

    # ---------- inference ----------

    def _detect_face(self, frame):
        import cv2
        import numpy as np

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        dets = self._face_detector.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5,
            minSize=(60, 60), flags=cv2.CASCADE_SCALE_IMAGE
        )
        if len(dets) == 0:
            h, w = frame.shape[:2]
            cx, cy = w // 2, h // 2
            sz = min(w, h) // 2
            face = frame[cy - sz:cy + sz, cx - sz:cx + sz]
            if face.size == 0:
                face = frame
        else:
            x, y, w_face, h_face = max(dets, key=lambda r: r[2] * r[3])
            mx, my = int(w_face * 0.2), int(h_face * 0.2)
            x1 = max(0, x - mx)
            y1 = max(0, y - my)
            x2 = min(frame.shape[1], x + w_face + mx)
            y2 = min(frame.shape[0], y + h_face + my)
            face = frame[y1:y2, x1:x2]
        return cv2.resize(face, (224, 224))

    def _predict_frames(self, frames) -> List[float]:
        if not frames:
            return []

        import numpy as np
        import torch
        import torch.nn.functional as F

        batch = []
        for img in frames:
            face = self._detect_face(img)
            import cv2
            face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            t = face_rgb.astype(np.float32).transpose(2, 0, 1) / 255.0
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
            t = (t - mean) / std
            batch.append(t)

        tensor = torch.from_numpy(np.stack(batch)).to(self._device)

        with torch.no_grad():
            with torch.amp.autocast(str(self._device)):
                logits = self._frame_model(tensor)
            probs = F.softmax(logits, dim=1)

        return probs[:, 1].cpu().tolist()

    def get_history(self, limit: int = 50) -> list:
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
                "frame_probs": r.frame_probs,
            })
            if len(results) >= limit:
                break
        return results


# ---------- singleton ----------

_service = None


def get_service(device: str = "auto"):
    global _service
    if _service is None:
        _service = InferenceService(device=device)
        _service.load()
    return _service


