"""Detection endpoint: upload video, run inference, return results."""
import uuid
from pathlib import Path

from fastapi import APIRouter, UploadFile, File, Form, Request
from starlette.exceptions import HTTPException

from serving.inference import get_service
from serving.schemas import DetectionResponse, HealthResponse

router = APIRouter(prefix="/api", tags=["detection"])

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
UPLOAD_DIR = PROJECT_ROOT / "serving" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".wmv"}
MAX_FILE_SIZE = 500 * 1024 * 1024  # 500 MB


@router.post("/detect", response_model=DetectionResponse)
async def detect_video(
    file: UploadFile = File(...),
    num_frames: int = Form(16),
):
    """Upload a video and run deepfake detection.

    Limits: 500 MB max, allowed formats only.
    """
    # --- Validation ---
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file selected")

    suffix = Path(file.filename).suffix.lower()
    if suffix not in ALLOWED_EXT:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported format '{suffix}'. Supported: {', '.join(sorted(ALLOWED_EXT))}",
        )

    # --- Save with size check ---
    job_id = uuid.uuid4().hex[:12]
    safe_name = f"{job_id}_{file.filename}"
    upload_path = UPLOAD_DIR / safe_name

    total_size = 0
    try:
        with open(upload_path, "wb") as f:
            while chunk := await file.read(8 * 1024 * 1024):  # 8MB chunks
                total_size += len(chunk)
                if total_size > MAX_FILE_SIZE:
                    f.close()
                    upload_path.unlink(missing_ok=True)
                    raise HTTPException(
                        status_code=413,
                        detail=f"File too large ({total_size / 1024 / 1024:.0f} MB). Maximum is 500 MB.",
                    )
                f.write(chunk)
    except HTTPException:
        raise
    except Exception as e:
        upload_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Failed to receive file: {e}")

    if total_size == 0:
        upload_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="File is empty")

    # --- Detection ---
    try:
        service = get_service()
        result = service.detect_video(
            video_path=str(upload_path),
            num_frames=num_frames,
            generate_report=True,
        )
    except ValueError as e:
        upload_path.unlink(missing_ok=True)
        msg = str(e)
        if "no frames" in msg.lower() or "cannot open" in msg.lower():
            raise HTTPException(
                status_code=400,
                detail="Cannot read this video file. It may be corrupted or in an unsupported codec.",
            )
        raise HTTPException(status_code=400, detail=msg)
    except RuntimeError as e:
        upload_path.unlink(missing_ok=True)
        msg = str(e)
        if "memory" in msg.lower() or "cuda" in msg.lower() or "out of" in msg.lower():
            raise HTTPException(
                status_code=503,
                detail="GPU memory exhausted. Try a smaller video or restart the application.",
            )
        raise HTTPException(status_code=500, detail=f"Detection error: {msg}")
    except Exception as e:
        upload_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Detection failed: {e}")

    # Cleanup uploaded file (report is kept)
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
