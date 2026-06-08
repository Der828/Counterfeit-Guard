"""Pytest fixtures for Counterfeit Guard serving tests.

Uses FastAPI TestClient for in-process ASGI testing (no server needed).
"""
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

# Ensure project root on path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture(scope="module")
def client():
    """FastAPI TestClient — module-scoped, reused across tests."""
    from serving.app import app
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def real_video_path():
    """Path to a known real video for testing."""
    p = PROJECT_ROOT / "data" / "raw" / "Celeb-DF_v2" / "Celeb-real" / "id0_0000.mp4"
    if p.exists():
        return str(p)
    pytest.skip("Real test video not found")


@pytest.fixture(scope="module")
def fake_video_path():
    """Path to a known fake video for testing (if available)."""
    p = PROJECT_ROOT / "data" / "raw" / "Celeb-DF_v2" / "Celeb-synthesis"
    if p.exists():
        fakes = sorted(p.glob("*.mp4"))
        if fakes:
            return str(fakes[0])
    pytest.skip("Fake test video not found")


@pytest.fixture
def sample_video_bytes(real_video_path):
    """Read test video bytes once."""
    with open(real_video_path, "rb") as f:
        return f.read()
