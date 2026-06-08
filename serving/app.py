"""
Counterfeit Guard — FastAPI Backend
====================================
Desktop deepfake detection service.

Endpoints:
  POST /api/detect     — upload video + run detection
  GET  /api/report/{fn} — serve HTML report
  GET  /api/health      — health check

Usage:
  python -m uvicorn serving.app:app --host 127.0.0.1 --port 8899
"""
import sys
from pathlib import Path

# Ensure project root on path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from serving.inference import get_service
from serving.routes.detect import router as detect_router
from serving.routes.report import router as report_router


# ---------- lifespan ----------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: preload models. Shutdown: release resources."""
    print("[App] Starting Counterfeit Guard API...")
    get_service()  # triggers model loading
    print("[App] Ready for requests.")
    yield
    print("[App] Shutting down.")


# ---------- app ----------

app = FastAPI(
    title="Counterfeit Guard API",
    description="Deepfake detection service for desktop deployment",
    version="1.0.0",
    lifespan=lifespan,
    servers=[],
    root_path="",
)

# CORS — allow local frontend dev servers
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:5173",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:5173",
        "tauri://localhost",
        "file://",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Routes
app.include_router(detect_router)
app.include_router(report_router)

# Static reports directory (alternative access via /reports/...)
reports_dir = PROJECT_ROOT / "serving" / "reports"
reports_dir.mkdir(parents=True, exist_ok=True)
app.mount("/reports", StaticFiles(directory=str(reports_dir)), name="reports")


# ---------- entry point ----------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "serving.app:app",
        host="127.0.0.1",
        port=8899,
        reload=False,
        log_level="info",
        server_header=False,
    )
