"""Detection endpoint: upload video, run inference, return results."""
import uuid
from pathlib import Path

from fastapi import APIRouter, UploadFile, File, Form, HTTPException

from serving.inference import get_service
from serving.schemas import DetectionResponse, HealthResponse

router = APIRouter(prefix="/api", tags=["detection"])

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
UPLOAD_DIR = PROJECT_ROOT / "serving" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".wmv"}


@router.post("/detect", response_model=DetectionResponse)
async def detect_video(
    file: UploadFile = File(...),
    num_frames: int = Form(16),
):
    """Upload a video and run deepfake detection."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")

    suffix = Path(file.filename).suffix.lower()
    if suffix not in ALLOWED_EXT:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported format: {suffix}. Allowed: {ALLOWED_EXT}",
        )

    job_id = uuid.uuid4().hex[:12]
    safe_name = f"{job_id}_{file.filename}"
    upload_path = UPLOAD_DIR / safe_name

    try:
        with open(upload_path, "wb") as f:
            while chunk := await file.read(1024 * 1024):
                f.write(chunk)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save file: {e}")

    try:
        service = get_service()
        result = service.detect_video(
            video_path=str(upload_path),
            num_frames=num_frames,
            generate_report=True,
        )
    except Exception as e:
        upload_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Detection failed: {e}")

    upload_path.unlink(missing_ok=True)

    return DetectionResponse(
        job_id=result.job_id,
        filename=result.filename,
        verdict=result.verdict,
        confidence=result.confidence,
        real_prob=result.real_prob,
        fake_prob=result.fake_prob,
        num_frames=result.num_frames,
        frame_probs=result.frame_probs,
        report_path=result.report_path,
        processing_time_ms=result.processing_time_ms,
    )


@router.get("/history")
async def get_history(limit: int = 50):
    """Get recent detection history, newest first."""
    service = get_service()
    return service.get_history(limit=limit)


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="ok",
        service="Counterfeit Guard API",
        version="1.0.0",
        model_loaded=get_service().is_loaded,
    )
