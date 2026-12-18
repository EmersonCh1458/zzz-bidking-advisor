# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for ZZZ Bidking Advisor.

Run via packaging/build_release.ps1.  The ONNX models are listed in datas so
PyInstaller always bundles exactly one copy under ``_internal/data/models``;
the release script copies the other ``data/`` assets beside the executable
but deliberately skips ``data/models`` to avoid a second multi-megabyte copy.
"""
from pathlib import Path

from PyInstaller.utils.hooks import collect_all

ROOT = Path(SPECPATH).resolve().parent
MODELS = ROOT / "data" / "models"
STATIC = ROOT / "src" / "zzz_auction" / "static"

# Keep the ONNX weights as the single internal copy.  ``data/models`` is
# intentionally not copied beside the exe by build_release.ps1.  The rest of
# ``data/`` (including ``characters/`` and ``characters_variants/``) is copied
# recursively beside the executable by build_release.ps1.
datas = [
    (str(STATIC), "zzz_auction/static"),
    (str(MODELS / "jev_student_int8.onnx"), "data/models"),
    (str(MODELS / "zzz_yolo11n_v2_1.onnx"), "data/models"),
    (str(MODELS / "zzz_ppg_policy_v5_best.onnx"), "data/models"),
    (str(MODELS / "zzz_ppg_buy_v5_best.onnx"), "data/models"),
    (str(MODELS / "zzz_ppg_auc_v5_best.onnx"), "data/models"),
    (str(MODELS / "zzz_ppg_snipe_v5_best.onnx"), "data/models"),
]
binaries = []
hiddenimports = [
    "pystray._win32",
    "uvicorn.logging",
    "uvicorn.loops.auto",
    "uvicorn.protocols.http.auto",
    "uvicorn.lifespan.on",
]
for package in ("rapidocr_onnxruntime", "customtkinter"):
    package_datas, package_binaries, package_hidden = collect_all(package)
    datas += package_datas
    binaries += package_binaries
    hiddenimports += package_hidden


a = Analysis(
    [str(ROOT / "packaging" / "launcher.py")],
    pathex=[str(ROOT / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)

# cv2's PyInstaller hook always pulls in the FFmpeg video backend.  This app
# only captures still frames (no VideoCapture/VideoWriter), so the ~41 MB DLL
# is dead weight in the release package.
a.binaries = [
    entry
    for entry in a.binaries
    if "opencv_videoio_ffmpeg" not in str(entry[0]).lower()
]

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ZZZ-Bidking-Advisor",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="ZZZ-Bidking-Advisor",
)
