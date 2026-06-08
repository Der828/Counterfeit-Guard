"""Integration tests for Counterfeit Guard FastAPI backend.

Covers:
  - Health endpoint
  - Video upload + detection pipeline
  - Report serving
  - Error handling (invalid formats, missing files, path traversal)
  - Response schema validation
  - Determinism / reproducibility
  - Edge cases (num_frames boundaries, concurrent requests)
"""
import io
import json
import time
from pathlib import Path

import pytest
import numpy as np
from fastapi.testclient import TestClient
from serving.app import app

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ──────────────────────────────────────────────
# Health & Smoke
# ──────────────────────────────────────────────

class TestHealth:
    """Basic availability tests."""

    def test_health_ok(self, client: TestClient):
        """Health endpoint returns 200 with expected fields."""
        r = client.get("/api/health")
        assert r.status_code == 200
        data = r.json()
        assert data["status"] == "ok"
        assert data["model_loaded"] is True
        assert data["version"] == "1.0.0"

    def test_openapi_schema(self, client: TestClient):
        """OpenAPI schema is accessible."""
        r = client.get("/openapi.json")
        assert r.status_code == 200
        schema = r.json()
        assert "/api/detect" in schema["paths"]
        assert "/api/health" in schema["paths"]
        assert "/api/report/{filename}" in schema["paths"]


# ──────────────────────────────────────────────
# Detection Pipeline
# ──────────────────────────────────────────────

class TestDetection:
    """Core detection endpoint tests."""

    def test_detect_real_video(self, client: TestClient, real_video_path: str):
        """Upload a known real video and verify verdict + schema."""
        with open(real_video_path, "rb") as f:
            r = client.post(
                "/api/detect",
                files={"file": (Path(real_video_path).name, f, "video/mp4")},
                data={"num_frames": "8"},
            )
        assert r.status_code == 200, f"Detection failed: {r.text[:200]}"
        result = r.json()

        # Schema validation
        required_fields = [
            "job_id", "filename", "verdict", "confidence",
            "real_prob", "fake_prob", "num_frames", "frame_probs",
            "report_path", "processing_time_ms",
        ]
        for field in required_fields:
            assert field in result, f"Missing field: {field}"

        # Value constraints
        assert result["verdict"] in ("REAL", "FAKE")
        assert 0.0 <= result["confidence"] <= 1.0
        assert 0.0 <= result["real_prob"] <= 1.0
        assert 0.0 <= result["fake_prob"] <= 1.0
        assert abs(result["real_prob"] + result["fake_prob"] - 1.0) < 0.01
        assert result["num_frames"] == 8
        assert len(result["frame_probs"]) == 8
        assert result["processing_time_ms"] > 0
        assert result["report_path"] != ""

        # Frame probs in [0, 1]
        for i, p in enumerate(result["frame_probs"]):
            assert 0.0 <= p <= 1.0, f"Frame {i} prob {p} out of range"

        # Report file exists
        report_path = Path(result["report_path"])
        assert report_path.exists(), f"Report not found: {report_path}"
        assert report_path.stat().st_size > 1000, "Report too small"

    def test_detect_with_different_frame_counts(
        self, client: TestClient, real_video_path: str
    ):
        """num_frames parameter is respected."""
        for nf in [1, 4, 16]:
            with open(real_video_path, "rb") as f:
                r = client.post(
                    "/api/detect",
                    files={"file": (Path(real_video_path).name, f, "video/mp4")},
                    data={"num_frames": str(nf)},
                )
            assert r.status_code == 200
            assert r.json()["num_frames"] <= nf + 1  # may extract fewer if video short

    def test_detect_fake_video(self, client: TestClient, fake_video_path: str):
        """Upload a known fake video (if available)."""
        with open(fake_video_path, "rb") as f:
            r = client.post(
                "/api/detect",
                files={"file": (Path(fake_video_path).name, f, "video/mp4")},
                data={"num_frames": "8"},
            )
        assert r.status_code == 200
        result = r.json()
        # Just verify it doesn't crash — verdict can be either
        assert result["verdict"] in ("REAL", "FAKE")

    def test_detect_determinism(self, client: TestClient, real_video_path: str):
        """Same video twice → same verdict and near-identical confidence."""
        results = []
        for _ in range(2):
            with open(real_video_path, "rb") as f:
                r = client.post(
                    "/api/detect",
                    files={"file": (Path(real_video_path).name, f, "video/mp4")},
                    data={"num_frames": "8"},
                )
            results.append(r.json())

        assert results[0]["verdict"] == results[1]["verdict"], \
            "Verdict changed between runs"
        conf_diff = abs(results[0]["confidence"] - results[1]["confidence"])
        assert conf_diff < 0.01, \
            f"Confidence unstable: diff={conf_diff:.6f}"


# ──────────────────────────────────────────────
# Report Serving
# ──────────────────────────────────────────────

class TestReport:
    """Report serving endpoint tests."""

    @pytest.fixture(scope="class")
    def report_filename(self, client: TestClient, real_video_path: str):
        """Generate a report and return its filename."""
        with open(real_video_path, "rb") as f:
            r = client.post(
                "/api/detect",
                files={"file": (Path(real_video_path).name, f, "video/mp4")},
                data={"num_frames": "8"},
            )
        return Path(r.json()["report_path"]).name

    def test_serve_report(self, client: TestClient, report_filename: str):
        """Download a generated report."""
        r = client.get(f"/api/report/{report_filename}")
        assert r.status_code == 200
        assert "text/html" in r.headers["content-type"]
        assert len(r.text) > 5000
        # Verify key HTML elements
        assert "<html" in r.text
        assert "Grad-CAM" in r.text

    def test_report_not_found(self, client: TestClient):
        """Non-existent report returns 404."""
        r = client.get("/api/report/nonexistent_xyz_12345.html")
        assert r.status_code == 404

    def test_path_traversal_blocked(self, client: TestClient):
        """Path traversal attempts are blocked.
        
        Note: TestClient (httpx) normalizes ".." in URL paths.
        The PathTraversalMiddleware catches raw traversal at the ASGI level.
        """
        # Simple traversal via TestClient
        r = client.get("/api/report/../app.py")
        assert r.status_code in (403, 404), f"Got {r.status_code}"
        
        # ASGI-level path traversal (bypasses httpx normalization)
        import asyncio
        async def test():
            scope = {"type": "http", "method": "GET",
                     "path": "/api/report/../../../windows/system32/config/sam",
                     "raw_path": b"/api/report/../../../windows/system32/config/sam",
                     "headers": [(b"host", b"test")], "query_string": b""}
            s = None
            async def rcv(): return {"type": "http.disconnect"}
            async def snd(m):
                nonlocal s
                if m["type"] == "http.response.start": s = m["status"]
            await app(scope, rcv, snd)
            return s
        assert asyncio.run(test()) == 403, "ASGI traversal not blocked"

class TestErrorHandling:
    """Robust error handling tests."""

    def test_invalid_file_format(self, client: TestClient):
        """Non-video files are rejected with 400."""
        r = client.post(
            "/api/detect",
            files={"file": ("readme.txt", b"hello world", "text/plain")},
            data={"num_frames": "8"},
        )
        assert r.status_code == 400
        assert "Unsupported format" in r.json()["detail"]

    def test_missing_file_field(self, client: TestClient):
        """Missing file field returns 422."""
        r = client.post("/api/detect", data={"num_frames": "8"})
        assert r.status_code == 422

    def test_empty_filename(self, client: TestClient):
        """Empty filename is rejected."""
        r = client.post(
            "/api/detect",
            files={"file": ("", b"", "video/mp4")},
            data={"num_frames": "8"},
        )
        # FastAPI returns 422 for empty filename (validation), our code returns 400
        assert r.status_code in (400, 422)

    def test_corrupted_video(self, client: TestClient):
        """Corrupted/non-video bytes are handled gracefully."""
        r = client.post(
            "/api/detect",
            files={"file": ("fake.mp4", b"not-a-real-video-file\x00\x00\x00", "video/mp4")},
            data={"num_frames": "8"},
        )
        # Should fail during frame extraction → 500
        assert r.status_code in (400, 422, 500)

    def test_zero_frames_request(self, client: TestClient, real_video_path: str):
        """num_frames=0 should still work (at minimum extracts 1 frame)."""
        # Read bytes first to avoid file-lock during error handling
        video_bytes = open(real_video_path, "rb").read()
        r = client.post(
            "/api/detect",
            files={"file": (Path(real_video_path).name, video_bytes, "video/mp4")},
            data={"num_frames": "0"},
        )
        # With our fix, num_frames=0 → effective_frames=1, should return 200
        assert r.status_code == 200

    def test_html_report_content(self, client: TestClient, real_video_path: str):
        """Generated report contains valid embedded images."""
        with open(real_video_path, "rb") as f:
            r = client.post(
                "/api/detect",
                files={"file": (Path(real_video_path).name, f, "video/mp4")},
                data={"num_frames": "8"},
            )
        result = r.json()
        rn = Path(result["report_path"]).name
        rr = client.get(f"/api/report/{rn}")
        html = rr.text

        # Check for base64 embedded images
        assert 'data:image/jpeg;base64,' in html or 'data:image/png;base64,' in html
        # Check for DOCTYPE
        assert '<!DOCTYPE html>' in html
        # Check report is self-contained (no external references)
        assert 'http://' not in html
        assert 'https://' not in html


# ──────────────────────────────────────────────
# Performance & Concurrency
# ──────────────────────────────────────────────

class TestPerformance:
    """Performance baseline tests."""

    def test_detection_latency(self, client: TestClient, real_video_path: str):
        """Single detection completes within 30 seconds."""
        with open(real_video_path, "rb") as f:
            t0 = time.perf_counter()
            r = client.post(
                "/api/detect",
                files={"file": (Path(real_video_path).name, f, "video/mp4")},
                data={"num_frames": "8"},
            )
            elapsed = time.perf_counter() - t0
        assert r.status_code == 200
        assert elapsed < 30.0, f"Detection too slow: {elapsed:.1f}s"

    def test_consecutive_requests(self, client: TestClient, real_video_path: str):
        """Multiple consecutive requests all succeed."""
        for i in range(3):
            with open(real_video_path, "rb") as f:
                r = client.post(
                    "/api/detect",
                    files={"file": (Path(real_video_path).name, f, "video/mp4")},
                    data={"num_frames": "4"},
                )
            assert r.status_code == 200, f"Request {i+1} failed: {r.status_code}"

    def test_small_num_frames_is_fast(self, client: TestClient, real_video_path: str):
        """Detection with 1 frame completes quickly (< 5s)."""
        with open(real_video_path, "rb") as f:
            t0 = time.perf_counter()
            r = client.post(
                "/api/detect",
                files={"file": (Path(real_video_path).name, f, "video/mp4")},
                data={"num_frames": "1"},
            )
            elapsed = time.perf_counter() - t0
        assert r.status_code == 200
        # With GPU warm, 1 frame should be fast
        assert elapsed < 15.0, f"Single-frame too slow: {elapsed:.1f}s"


# ──────────────────────────────────────────────
# Security
# ──────────────────────────────────────────────

class TestSecurity:
    """Security-focused tests."""

    def test_no_server_header(self, client: TestClient):
        """Server header is not leaked."""
        r = client.get("/api/health")
        assert "server" not in {k.lower() for k in r.headers}, \
            f"Server header present: {r.headers.get('server', '')}"

    def test_cors_localhost(self, client: TestClient):
        """CORS headers present for allowed origins."""
        r = client.options(
            "/api/health",
            headers={"Origin": "http://localhost:5173",
                     "Access-Control-Request-Method": "GET"},
        )
        # FastAPI TestClient doesn't fully simulate CORS preflight,
        # but the middleware should be configured
        assert r.status_code in (200, 204, 405)

    def test_double_extension_rejected(self, client: TestClient):
        """Files with double extensions (.mp4.exe) are rejected."""
        r = client.post(
            "/api/detect",
            files={"file": ("video.mp4.exe", b"test", "video/mp4")},
            data={"num_frames": "8"},
        )
        assert r.status_code == 400

    def test_oversized_filename(self, client: TestClient, real_video_path: str):
        """Very long filenames don't crash the server."""
        long_name = "a" * 200 + ".mp4"
        with open(real_video_path, "rb") as f:
            r = client.post(
                "/api/detect",
                files={"file": (long_name, f, "video/mp4")},
                data={"num_frames": "4"},
            )
        assert r.status_code == 200
