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
# PyInstaller onedir: _MEIPASS = _internal/, project root = parent dir
import os as _ospath
if getattr(sys, "frozen", False):
    _mp = Path(sys._MEIPASS)
    PROJECT_ROOT = _mp
else:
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


# Security: block path traversal in raw URLs (before Starlette normalizes "..")
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

class PathTraversalMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        # Check raw path (before normalization) for traversal attempts
        raw = request.scope.get("path", "")
        if ".." in raw:
            return JSONResponse(status_code=403, content={"detail": "Access denied"})
        response = await call_next(request)
        return response

app.add_middleware(PathTraversalMiddleware)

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



# ---------- production mode: serve frontend ----------

FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"
if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    from fastapi.responses import FileResponse

    @app.get("/favicon.svg", include_in_schema=False)
    async def favicon():
        return FileResponse(FRONTEND_DIST / "favicon.svg")

    @app.get("/icons.svg", include_in_schema=False)
    async def icons():
        return FileResponse(FRONTEND_DIST / "icons.svg")

    @app.get("/{full_path:path}", include_in_schema=False)
    async def spa_fallback(full_path: str):
        if full_path.startswith("api/") or full_path.startswith("reports/") or ".." in full_path:
            from fastapi import HTTPException
            raise HTTPException(status_code=404, detail="Not found")
        return FileResponse(FRONTEND_DIST / "index.html")

    @app.get("/", include_in_schema=False)
    async def root():
        return FileResponse(FRONTEND_DIST / "index.html")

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
