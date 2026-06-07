"""
视频预处理与数据准备工具。
"""
from pathlib import Path


def list_video_files(root: str, extensions=None):
    """递归列出目录下所有视频文件。"""
    if extensions is None:
        extensions = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
    root = Path(root)
    videos = []
    for p in root.rglob("*"):
        if p.suffix.lower() in extensions:
            videos.append(str(p))
    return sorted(videos)


def count_dataset(root: str):
    """统计数据集规模。"""
    root = Path(root)
    real_dir = root / "real"
    fake_dir = root / "fake"

    result = {}
    for label_name, d in [("real", real_dir), ("fake", fake_dir)]:
        if d.exists():
            files = list(d.glob("*"))
            result[label_name] = len([f for f in files if f.is_file()])
        else:
            result[label_name] = 0
    result["total"] = result["real"] + result["fake"]
    return result
