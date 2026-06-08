"""Pydantic schemas for API request/response models."""
from typing import List, Optional
from pydantic import BaseModel, Field


class DetectionResponse(BaseModel):
    """Response model for POST /api/detect."""
    job_id: str = Field(..., description="Unique job identifier")
    filename: str = Field(..., description="Original video filename")
    verdict: str = Field(..., description="Detection verdict: REAL or FAKE")
    confidence: float = Field(..., ge=0.0, le=1.0,
                              description="Confidence score (0-1)")
    real_prob: float = Field(..., ge=0.0, le=1.0)
    fake_prob: float = Field(..., ge=0.0, le=1.0)
    num_frames: int = Field(..., ge=1, description="Number of frames analyzed")
    frame_probs: List[float] = Field(default_factory=list,
                                     description="Per-frame fake probabilities")
    report_path: str = Field(default="", description="Path to HTML report")
    processing_time_ms: float = Field(default=0.0,
                                      description="Total processing time in ms")


class HealthResponse(BaseModel):
    """Response model for GET /api/health."""
    status: str = "ok"
    service: str = "Counterfeit Guard API"
    version: str = "1.0.0"
    model_loaded: bool = True


class ErrorResponse(BaseModel):
    """Standard error response."""
    detail: str = Field(..., description="Error description")
