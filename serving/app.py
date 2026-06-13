"""
Counterfeit Guard — FastAPI Backend
====================================
Desktop deepfake detection service.

Endpoints:
  POST /api/detect     — upload video + run detection
  GET  /api/report/{fn} — serve HTML report
  GET  /api/health      — health check
  GET  /api/startup-status — model loading progress (for splash page)

Usage:
  python -m uvicorn serving.app:app --host 127.0.0.1 --port 8899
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

import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI
from starlette.middleware.cors import CORSMiddleware
from starlette.staticfiles import StaticFiles

from serving.routes.detect import router as detect_router
from serving.routes.report import router as report_router

_model_ready = False


# ---------- lifespan ----------

async def _load_model_background():
    """Load model in background thread so HTTP server starts immediately."""
    global _model_ready
    from serving.inference import get_service  # lazy import — torch not loaded yet
    await asyncio.sleep(0.3)
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, get_service)
    _model_ready = True
    print("[App] Model loaded. Ready for requests.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("[App] Starting Counterfeit Guard API...")
    asyncio.create_task(_load_model_background())
    print("[App] HTTP server ready, model loading in background.")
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


from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse


class PathTraversalMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        raw = request.scope.get("path", "")
        if ".." in raw:
            return JSONResponse(status_code=403, content={"detail": "Access denied"})
        response = await call_next(request)
        return response


app.add_middleware(PathTraversalMiddleware)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:5173",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:5173",
        "tauri://localhost",
        "null",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(detect_router)
app.include_router(report_router)

reports_dir = PROJECT_ROOT / "serving" / "reports"
reports_dir.mkdir(parents=True, exist_ok=True)
app.mount("/reports", StaticFiles(directory=str(reports_dir)), name="reports")


# ---------- serve frontend ----------

FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"
if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    from starlette.responses import FileResponse

    @app.get("/favicon.svg", include_in_schema=False)
    async def favicon():
        return FileResponse(FRONTEND_DIST / "favicon.svg")

    @app.get("/icons.svg", include_in_schema=False)
    async def icons():
        return FileResponse(FRONTEND_DIST / "icons.svg")

    @app.get("/api/startup-status", include_in_schema=False)
    async def startup_status():
        return {"ready": _model_ready, "status": "ready" if _model_ready else "starting"}

    @app.get("/splash.html", include_in_schema=False)
    async def splash():
        return FileResponse(FRONTEND_DIST / "splash.html")

    @app.get("/{full_path:path}", include_in_schema=False)
    async def spa_fallback(full_path: str):
        if full_path.startswith("api/") or full_path.startswith("reports/") or ".." in full_path:
            from starlette.exceptions import HTTPException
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
