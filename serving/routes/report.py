"""Report serving endpoint: serve generated HTML reports."""
from pathlib import Path

from fastapi import APIRouter
from starlette.exceptions import HTTPException
from starlette.responses import FileResponse

router = APIRouter(prefix="/api", tags=["report"])

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
REPORTS_DIR = PROJECT_ROOT / "serving" / "reports"


@router.get("/report/{filename}")
async def get_report(filename: str):
    """Serve a generated HTML report file."""
    report_path = REPORTS_DIR / filename

    # Security: prevent path traversal
    resolved = report_path.resolve()
    if not str(resolved).startswith(str(REPORTS_DIR.resolve())):
        raise HTTPException(status_code=403, detail="Access denied")

    if not resolved.exists():
        raise HTTPException(status_code=404, detail="Report not found")

    return FileResponse(
        path=str(resolved),
        media_type="text/html; charset=utf-8",
        filename=filename,
    )
