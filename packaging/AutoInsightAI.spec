# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller specification for packaging AutoInsight AI as a Windows desktop app."""

from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

project_root = Path(SPECPATH).resolve().parent

datas = [
    (str(project_root / "assets"), "assets"),
]
datas += collect_data_files("plotly")
datas += collect_data_files("reportlab")

hiddenimports = (
    collect_submodules("sklearn.utils")
    + collect_submodules("sklearn.tree")
    + collect_submodules("sklearn.ensemble")
    + [
        "openpyxl.cell._writer",
        "xlrd",
        "PySide6.QtWebEngineWidgets",
        "PySide6.QtWebEngineCore",
    ]
)

a = Analysis(
    [str(project_root / "main.py")],
    pathex=[str(project_root)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["pytest", "tkinter"],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="AutoInsightAI",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="AutoInsightAI",
)
