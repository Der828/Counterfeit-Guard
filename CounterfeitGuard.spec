# -*- mode: python ; coding: utf-8 -*-
import sys
from pathlib import Path

here = Path.cwd()

a = Analysis(
    ['CounterfeitGuard.py'],
    pathex=[str(here)],
    binaries=[],
    datas=[
        (str(here / 'frontend' / 'dist'), 'frontend/dist'),
        (str(here / 'checkpoints'), 'checkpoints'),
        (str(here / 'configs'), 'configs'),
    ],
    hiddenimports=[
        'torch', 'torchvision',
        'numpy', 'cv2',
        'PIL', 'sklearn', 'matplotlib',
        'insightface', 'onnxruntime',
        'fastapi', 'uvicorn', 'starlette',
        'pydantic', 'aiofiles',
        'jinja2', 'python_multipart',
        'serving', 'serving.app', 'serving.inference',
        'serving.routes', 'serving.routes.detect',
        'serving.routes.report', 'serving.schemas',
        'src.models', 'src.models.backbone',
        'src.models.temporal',
        'src.explanation', 'src.explanation.heatmap',
        'src.explanation.report', 'src.explanation.temporal_curve',
        'src.features', 'src.features.dct',
        'src.data', 'src.data.preprocessing', 'src.data.clip_dataset',
        'src.training', 'src.training.pseudo_labeler',
        'src.training.iterative_refiner',
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=None,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=None)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='CounterfeitGuard',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='CounterfeitGuard',
)
