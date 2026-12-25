import argparse
from collections import deque
import html as html_lib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import gradio as gr
import onnxruntime
import psutil

from roop.asset_db import AssetHashDB, compute_file_hashes

HEADS_DIR = os.path.abspath("heads")
INPUTS_DIR = os.path.abspath("inputs")
OUTPUTS_DIR = os.path.abspath("outputs")

for _d in (HEADS_DIR, INPUTS_DIR, OUTPUTS_DIR):
    os.makedirs(_d, exist_ok=True)

_DRIVE_CACHE_DIR = "/content/drive/MyDrive/roop_cache"
ASSET_DB_PATH = (
    os.path.join(_DRIVE_CACHE_DIR, "roop_assets.db")
    if os.path.isdir(_DRIVE_CACHE_DIR)
    else os.path.abspath("roop_assets.db")
)
ASSET_DB = AssetHashDB(ASSET_DB_PATH)

CATEGORY_DIRS: Dict[str, str] = {
    "生成产物 (outputs)": OUTPUTS_DIR,
    "上传素材 (inputs)": INPUTS_DIR,
    "AI 人物库 (heads)": HEADS_DIR,
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
ARCHIVE_EXTS = {".zip"}
ASSET_EXTS = IMAGE_EXTS | VIDEO_EXTS | ARCHIVE_EXTS

DEFAULT_FACE_SIM_DIST = 0.95
TQDM_RE = re.compile(r"(\d+)/(\d+)\s+\[([^,\]]+)(?:,\s*([^,\]]+))?")

CUSTOM_CSS = """
html, body, gradio-app, .gradio-container {
    background: #f3f5f9 !important;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Inter", "PingFang SC", sans-serif !important;
}
.gradio-container {
    max-width: 1480px !important;
    width: 100% !important;
    margin: 0 auto !important;
    padding: 14px 20px 28px !important;
}

/* Slim single-line top bar */
.topbar-shell {
    background: linear-gradient(120deg, #0f172a 0%, #1e293b 65%, #312e81 100%) !important;
    border-radius: 12px !important;
    padding: 8px 16px !important;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.12) !important;
    align-items: center !important;
    margin-bottom: 4px !important;
    gap: 10px !important;
}
.topbar-shell .block {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
}
.studio-topbar-left {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
    color: #f8fafc;
}
.studio-brand {
    display: flex;
    align-items: baseline;
    gap: 12px;
}
.studio-brand h1 {
    margin: 0 !important;
    font-size: 1.08rem !important;
    font-weight: 700 !important;
    color: #ffffff !important;
    letter-spacing: -0.01em;
}
.studio-brand span {
    font-size: 0.8rem;
    color: #94a3b8;
}
.studio-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
}
.studio-pill {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    background: rgba(255, 255, 255, 0.10);
    color: #e2e8f0;
    border: 1px solid rgba(255, 255, 255, 0.14);
}
.monitor-pill-btn {
    background: rgba(16, 185, 129, 0.20) !important;
    color: #a7f3d0 !important;
    border: 1px solid rgba(16, 185, 129, 0.42) !important;
    border-radius: 999px !important;
    font-size: 0.78rem !important;
    font-weight: 650 !important;
    padding: 5px 13px !important;
    min-height: 30px !important;
    height: 30px !important;
    white-space: nowrap !important;
    box-shadow: none !important;
}
.monitor-pill-btn:hover {
    background: rgba(16, 185, 129, 0.32) !important;
    color: #ffffff !important;
}
.queue-pill-btn {
    background: rgba(99, 102, 241, 0.24) !important;
    color: #e0e7ff !important;
    border: 1px solid rgba(129, 140, 248, 0.50) !important;
    border-radius: 999px !important;
    font-size: 0.78rem !important;
    font-weight: 650 !important;
    padding: 5px 13px !important;
    min-height: 30px !important;
    height: 30px !important;
    white-space: nowrap !important;
    box-shadow: none !important;
}
.queue-pill-btn:hover {
    background: rgba(99, 102, 241, 0.38) !important;
    color: #ffffff !important;
}
.floating-popover-wrap {
    position: fixed !important;
    top: 64px !important;
    right: 22px !important;
    width: min(620px, calc(100vw - 44px)) !important;
    z-index: 9999 !important;
    margin: 0 !important;
    padding: 0 !important;
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    display: none !important;
}
.floating-popover-wrap.popover-open {
    display: block !important;
}
.floating-popover-wrap.telemetry-popover {
    width: min(680px, calc(100vw - 44px)) !important;
}
.queue-drawer {
    background: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 14px;
    box-shadow: 0 20px 48px rgba(15, 23, 42, 0.24), 0 4px 12px rgba(15, 23, 42, 0.08);
    margin: 0;
    overflow: hidden;
}
.qd-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 11px 16px;
    background: #f8fafc;
    border-bottom: 1px solid #e2e8f0;
    gap: 10px;
}
.qd-title {
    font-size: 0.88rem;
    font-weight: 700;
    color: #0f172a;
}
.qd-sub {
    font-size: 0.76rem;
    color: #64748b;
}
.qd-list {
    max-height: min(460px, calc(100vh - 200px));
    overflow-y: auto;
    padding: 8px 12px;
    display: flex;
    flex-direction: column;
    gap: 7px;
}
.qd-item {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 10px 12px;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    background: #ffffff;
    transition: border-color 0.15s, background 0.15s;
}
.qd-item.running {
    border-color: #818cf8;
    background: #f5f7ff;
}
.qd-item.pending {
    cursor: grab;
}
.qd-item.pending:active {
    cursor: grabbing;
}
.qd-item.drag-over {
    border: 2px dashed #4f46e5 !important;
    background: #eef2ff !important;
}
.qd-left {
    display: flex;
    align-items: center;
    gap: 10px;
    min-width: 0;
    flex: 1;
}
.qd-handle {
    color: #94a3b8;
    font-size: 0.95rem;
    user-select: none;
    flex-shrink: 0;
}
.qd-info {
    min-width: 0;
    flex: 1;
}
.qd-name-row {
    display: flex;
    align-items: center;
    gap: 7px;
    flex-wrap: wrap;
}
.qd-id {
    font-size: 0.72rem;
    font-weight: 700;
    color: #4f46e5;
    background: #eef2ff;
    padding: 1px 6px;
    border-radius: 5px;
}
.qd-filename {
    font-size: 0.84rem;
    font-weight: 600;
    color: #0f172a;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    max-width: 380px;
}
.qd-meta {
    font-size: 0.74rem;
    color: #64748b;
}
.qd-prog-text {
    font-size: 0.74rem;
    color: #475569;
    margin-top: 3px;
}
.qd-bar-bg {
    height: 5px;
    background: #e2e8f0;
    border-radius: 999px;
    overflow: hidden;
    margin-top: 5px;
}
.qd-bar-fill {
    height: 100%;
    background: linear-gradient(90deg, #6366f1, #10b981);
    transition: width 0.3s;
}
.qd-actions {
    display: flex;
    align-items: center;
    gap: 6px;
    flex-shrink: 0;
}
.qd-btn {
    border: 1px solid #cbd5e1;
    background: #ffffff;
    color: #334155;
    border-radius: 7px;
    padding: 4px 9px;
    font-size: 0.76rem;
    font-weight: 600;
    cursor: pointer;
    text-decoration: none !important;
    display: inline-flex;
    align-items: center;
    gap: 3px;
}
.qd-btn:hover {
    border-color: #6366f1;
    color: #4f46e5;
    background: #f8fafc;
}
.qd-btn.danger {
    border-color: #fecaca;
    color: #dc2626;
    background: #fef2f2;
}
.qd-btn.danger:hover {
    background: #fee2e2;
}
.qd-btn.download {
    border-color: #10b981;
    color: #ffffff !important;
    background: #10b981;
}
.qd-btn.download:hover {
    background: #059669;
}
.qd-footer {
    padding: 9px 16px;
    background: #f8fafc;
    border-top: 1px solid #e2e8f0;
    font-size: 0.76rem;
    color: #64748b;
    display: flex;
    align-items: center;
    justify-content: space-between;
}
.qd-empty {
    text-align: center;
    padding: 26px 12px;
    color: #94a3b8;
    font-size: 0.84rem;
}
.hidden-bridge {
    position: fixed !important;
    left: -9999px !important;
    top: -9999px !important;
    width: 1px !important;
    height: 1px !important;
    opacity: 0 !important;
    pointer-events: none !important;
}
.instant-dropzone {
    border: 2px dashed #818cf8;
    border-radius: 12px;
    background: linear-gradient(135deg, #f5f7ff 0%, #f8fafc 100%);
    padding: 18px 14px;
    text-align: center;
    cursor: pointer;
    transition: border-color 0.15s, background 0.15s, transform 0.1s;
    margin-bottom: 8px;
}
.instant-dropzone:hover, .instant-dropzone.dz-over {
    border-color: #4f46e5;
    background: #eef2ff;
}
.dz-title {
    font-size: 0.9rem;
    font-weight: 700;
    color: #1e293b;
}
.dz-sub {
    font-size: 0.77rem;
    color: #64748b;
    margin-top: 4px;
}
.dz-status {
    margin-top: 8px;
    font-size: 0.78rem;
    font-weight: 600;
    color: #4f46e5;
    min-height: 18px;
}
.dz-status.hit {
    color: #059669;
}
.telemetry-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 14px 18px;
    box-shadow: 0 8px 24px rgba(15, 23, 42, 0.08);
    margin-bottom: 6px;
}
.telemetry-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 10px;
}
.telemetry-title {
    font-size: 0.88rem;
    font-weight: 700;
    color: #0f172a;
}
.telemetry-metrics {
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
    font-size: 0.79rem;
    color: #475569;
}
.telemetry-dot {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 999px;
    margin-right: 5px;
}

/* Main 2-column workbench: fixed left sidebar + fluid right workspace */
.workbench-row {
    align-items: flex-start !important;
    gap: 16px !important;
}
.sidebar-col {
    flex: 0 0 300px !important;
    max-width: 300px !important;
    min-width: 280px !important;
    background: #ffffff !important;
    border: 1px solid #e2e8f0 !important;
    border-radius: 14px !important;
    padding: 16px !important;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04) !important;
    gap: 10px !important;
}
.workspace-col {
    flex: 1 1 0% !important;
    min-width: 0 !important;
}

/* Clean white cards in workspace */
.panel-card {
    background: #ffffff !important;
    border: 1px solid #e2e8f0 !important;
    border-radius: 14px !important;
    padding: 16px !important;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04) !important;
}
.card-title {
    font-size: 0.9rem !important;
    font-weight: 650 !important;
    color: #1e293b !important;
    margin: 0 0 6px 0 !important;
}
.field-label {
    font-size: 0.8rem !important;
    font-weight: 600 !important;
    color: #475569 !important;
    margin: 4px 0 -4px 0 !important;
}
.sidebar-divider {
    border-top: 1px solid #f1f5f9;
    margin: 4px 0;
}

/* Remove clunky Gradio form/block grey boxes */
.sidebar-col .block:not(.accordion),
.panel-card .block:not(.accordion) {
    border: none !important;
    box-shadow: none !important;
    background: transparent !important;
}
.sidebar-col .form,
.panel-card .form {
    border: none !important;
    box-shadow: none !important;
    background: transparent !important;
}
.sidebar-col .accordion,
.panel-card .accordion {
    border: 1px solid #e2e8f0 !important;
    border-radius: 10px !important;
    background: #f8fafc !important;
    box-shadow: none !important;
}

/* Clean inputs */
.sidebar-col input[type="text"],
.sidebar-col input[type="number"],
.sidebar-col .wrap-inner,
.panel-card input[type="text"],
.panel-card input[type="number"],
.panel-card .wrap-inner {
    border-radius: 9px !important;
    border: 1px solid #cbd5e1 !important;
    background: #f8fafc !important;
}

/* Align inline toolbars */
.align-end {
    align-items: flex-end !important;
    gap: 8px !important;
}
.align-center {
    align-items: center !important;
    gap: 8px !important;
}

/* Clean tabs */
.tabs > .tab-nav {
    border-bottom: 1px solid #e2e8f0 !important;
    margin-bottom: 12px !important;
    gap: 6px !important;
}
.tabs > .tab-nav button {
    font-weight: 600 !important;
    font-size: 0.88rem !important;
    padding: 7px 14px !important;
    border-radius: 8px 8px 0 0 !important;
}

.asset-checkboxes .wrap {
    max-height: 200px;
    overflow-y: auto;
    padding: 8px;
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
}

footer {
    display: none !important;
}
"""


def detect_default_provider() -> str:
    providers = [p.replace("ExecutionProvider", "").lower() for p in onnxruntime.get_available_providers()]
    if "cuda" in providers:
        return "cuda"
    return "cpu"


EXECUTION_PROVIDER = detect_default_provider()
DEFAULT_THREADS = 4


def detect_default_encoder() -> str:
    if EXECUTION_PROVIDER != "cuda":
        return "libx264"
    try:
        out = subprocess.check_output(
            ["ffmpeg", "-hide_banner", "-encoders"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        if "h264_nvenc" in out:
            return "h264_nvenc"
    except Exception:
        pass
    return "libx264"


DEFAULT_VIDEO_ENCODER = detect_default_encoder()

# ---------------------------------------------------------------------------
# Background GPU / CPU Telemetry Sampler (30-minute rolling window)
# ---------------------------------------------------------------------------

METRICS_LOCK = threading.Lock()
METRICS_HISTORY = deque(maxlen=600)  # 600 * 3s = 30 minutes
_SAMPLER_STARTED = False


def sample_hardware_once() -> Dict:
    cpu_pct = float(psutil.cpu_percent(interval=None))
    gpu_pct = None
    vram_used_gb = 0.0
    vram_total_gb = 0.0
    gpu_name = ""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        ).strip()
        if out:
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            if len(parts) >= 4:
                gpu_name = parts[0]
                gpu_pct = float(parts[1])
                vram_used_gb = float(parts[2]) / 1024.0
                vram_total_gb = float(parts[3]) / 1024.0
    except Exception:
        pass

    return {
        "ts": time.time(),
        "cpu": round(cpu_pct, 1),
        "gpu": round(gpu_pct, 1) if gpu_pct is not None else None,
        "vram_used": round(vram_used_gb, 2),
        "vram_total": round(vram_total_gb, 1),
        "gpu_name": gpu_name,
    }


def start_metrics_sampler():
    global _SAMPLER_STARTED
    if _SAMPLER_STARTED:
        return
    _SAMPLER_STARTED = True
    psutil.cpu_percent(interval=None)
    with METRICS_LOCK:
        METRICS_HISTORY.append(sample_hardware_once())

    def _loop():
        while True:
            time.sleep(3.0)
            try:
                sample = sample_hardware_once()
                with METRICS_LOCK:
                    METRICS_HISTORY.append(sample)
            except Exception:
                pass

    threading.Thread(target=_loop, daemon=True).start()


def get_monitor_pill_label(is_open: bool = False) -> str:
    with METRICS_LOCK:
        latest = METRICS_HISTORY[-1] if METRICS_HISTORY else None
    arrow = "▴" if is_open else "▾"
    if not latest:
        return f"⚡ GPU -- · CPU -- {arrow}"
    gpu_str = f"{latest['gpu']:.0f}%" if latest["gpu"] is not None else "N/A"
    return f"⚡ GPU {gpu_str} · CPU {latest['cpu']:.0f}% {arrow}"


def render_telemetry_card_html() -> str:
    with METRICS_LOCK:
        samples = list(METRICS_HISTORY)

    if not samples:
        return '<div class="telemetry-card">正在采集硬件监控数据...</div>'

    latest = samples[-1]
    now_ts = latest["ts"]
    window_sec = 1800.0  # 30 minutes
    start_ts = now_ts - window_sec

    w, h = 880, 145
    pad_l, pad_r, pad_t, pad_b = 34, 14, 12, 22
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    def to_xy(ts_val: float, pct: float) -> Tuple[float, float]:
        x_ratio = min(max((ts_val - start_ts) / window_sec, 0.0), 1.0)
        y_ratio = min(max(pct / 100.0, 0.0), 1.0)
        return pad_l + x_ratio * plot_w, pad_t + (1.0 - y_ratio) * plot_h

    def build_path(key: str) -> Tuple[str, str]:
        pts = [(to_xy(s["ts"], s[key])) for s in samples if s[key] is not None]
        if not pts:
            return "", ""
        if len(pts) == 1:
            x, y = pts[0]
            pts = [(max(pad_l, x - 6), y), (x, y)]
        line = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts))
        base_y = pad_t + plot_h
        area = f"{line} L{pts[-1][0]:.1f},{base_y:.1f} L{pts[0][0]:.1f},{base_y:.1f} Z"
        return line, area

    gpu_line, gpu_area = build_path("gpu")
    cpu_line, cpu_area = build_path("cpu")

    gpu_vals = [s["gpu"] for s in samples if s["gpu"] is not None]
    cpu_vals = [s["cpu"] for s in samples]
    gpu_cur = f"{latest['gpu']:.0f}%" if latest["gpu"] is not None else "N/A"
    gpu_peak = f"{max(gpu_vals):.0f}%" if gpu_vals else "N/A"
    cpu_cur = f"{latest['cpu']:.0f}%"
    cpu_peak = f"{max(cpu_vals):.0f}%" if cpu_vals else "0%"
    vram_str = (
        f"{latest['vram_used']:.1f} / {latest['vram_total']:.0f} GB"
        if latest["vram_total"] > 0
        else "N/A"
    )
    gpu_label = latest["gpu_name"] or EXECUTION_PROVIDER.upper()

    grid_svg = ""
    for pct in (0, 25, 50, 75, 100):
        y = pad_t + (1.0 - pct / 100.0) * plot_h
        grid_svg += (
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w - pad_r}" y2="{y:.1f}" '
            f'stroke="#e2e8f0" stroke-dasharray="3,3" stroke-width="1"/>'
            f'<text x="{pad_l - 6}" y="{y + 3:.1f}" text-anchor="end" font-size="10" fill="#94a3b8">{pct}%</text>'
        )

    time_labels = ""
    for mins_ago, label in ((30, "-30m"), (20, "-20m"), (10, "-10m"), (0, "现在")):
        x = pad_l + (1.0 - mins_ago / 30.0) * plot_w
        anchor = "start" if mins_ago == 30 else ("end" if mins_ago == 0 else "middle")
        time_labels += f'<text x="{x:.1f}" y="{h - 5}" text-anchor="{anchor}" font-size="10" fill="#94a3b8">{label}</text>'

    gpu_svg = (
        f'<path d="{gpu_area}" fill="rgba(16, 185, 129, 0.14)"/>'
        f'<path d="{gpu_line}" fill="none" stroke="#10b981" stroke-width="2" stroke-linejoin="round"/>'
        if gpu_line
        else ""
    )
    cpu_svg = (
        f'<path d="{cpu_area}" fill="rgba(99, 102, 241, 0.10)"/>'
        f'<path d="{cpu_line}" fill="none" stroke="#6366f1" stroke-width="1.8" stroke-linejoin="round"/>'
        if cpu_line
        else ""
    )

    return f"""
    <div class="telemetry-card">
      <div class="telemetry-head">
        <div class="telemetry-title">📊 过去 30 分钟硬件利用率（{gpu_label} · 编码器 {DEFAULT_VIDEO_ENCODER}）</div>
        <div class="telemetry-metrics">
          <span><i class="telemetry-dot" style="background:#10b981"></i><b>GPU</b> {gpu_cur}（峰值 {gpu_peak}）</span>
          <span><b>VRAM</b> {vram_str}</span>
          <span><i class="telemetry-dot" style="background:#6366f1"></i><b>CPU</b> {cpu_cur}（峰值 {cpu_peak}）</span>
        </div>
      </div>
      <svg viewBox="0 0 {w} {h}" width="100%" height="145" preserveAspectRatio="none" style="display:block;">
        {grid_svg}
        {cpu_svg}
        {gpu_svg}
        {time_labels}
      </svg>
    </div>
    """


# ---------------------------------------------------------------------------
# Path & Asset Helpers
# ---------------------------------------------------------------------------

def sanitize_name(name: str, fallback: str = "untitled") -> str:
    cleaned = re.sub(r'[\\/:*?"<>|]+', "_", (name or "").strip())
    cleaned = cleaned.strip(". ")
    return cleaned or fallback


def is_within_dir(path: str, root: str) -> bool:
    try:
        Path(path).resolve().relative_to(Path(root).resolve())
        return True
    except ValueError:
        return False


def list_head_choices() -> List[Tuple[str, str]]:
    if not os.path.isdir(HEADS_DIR):
        return []
    result = []
    for root, _, files in os.walk(HEADS_DIR):
        for fname in sorted(files):
            if Path(fname).suffix.lower() in IMAGE_EXTS:
                full_p = os.path.join(root, fname)
                rel = os.path.relpath(full_p, HEADS_DIR).replace("\\", "/")
                result.append((rel, full_p))
    return sorted(result, key=lambda x: x[0])


def list_subfolders(base_dir: str) -> List[str]:
    folders = ["."]
    if os.path.isdir(base_dir):
        for root, dirs, _ in os.walk(base_dir):
            dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d != "temp")
            for d in dirs:
                rel = os.path.relpath(os.path.join(root, d), base_dir)
                folders.append(rel.replace("\\", "/"))
    return folders


def scan_assets(base_dir: str, folder_filter: str = "全部") -> List[Dict]:
    items = []
    if not os.path.isdir(base_dir):
        return items

    for root, dirs, files in os.walk(base_dir):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d != "temp")
        rel_dir = os.path.relpath(root, base_dir).replace("\\", "/")
        if folder_filter != "全部" and rel_dir != folder_filter:
            continue
        for fname in files:
            if fname.startswith("."):
                continue
            ext = Path(fname).suffix.lower()
            if ext not in ASSET_EXTS:
                continue
            full_path = os.path.join(root, fname)
            try:
                st = os.stat(full_path)
            except OSError:
                continue
            if ext in VIDEO_EXTS:
                kind = "视频"
            elif ext in IMAGE_EXTS:
                kind = "图片"
            else:
                kind = "压缩包"
            rel_path = os.path.relpath(full_path, base_dir).replace("\\", "/")
            items.append({
                "rel_path": rel_path,
                "full_path": full_path,
                "name": fname,
                "folder": rel_dir,
                "kind": kind,
                "size_mb": round(st.st_size / (1024 * 1024), 2),
                "mtime": st.st_mtime,
                "mtime_str": datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M"),
            })

    items.sort(key=lambda x: x["mtime"], reverse=True)
    return items


def archive_uploaded_input(src_path: str, subfolder: str = ".") -> Optional[str]:
    if not src_path or not os.path.isfile(src_path):
        return None
    # Check SQLite MD5/SHA256 index first to avoid duplicate storage
    try:
        md5_val, sha256_val = compute_file_hashes(src_path)
        existing = ASSET_DB.find_by_hash(md5=md5_val, categories=["inputs", "outputs", "heads"])
        if existing and os.path.isfile(existing["abs_path"]):
            return existing["abs_path"]
    except Exception:
        md5_val, sha256_val = None, None

    target_dir = INPUTS_DIR if subfolder in ("", ".", None) else os.path.join(INPUTS_DIR, sanitize_name(subfolder))
    os.makedirs(target_dir, exist_ok=True)
    fname = os.path.basename(src_path)
    dst = os.path.join(target_dir, fname)
    try:
        if os.path.abspath(src_path) == os.path.abspath(dst):
            ASSET_DB.register_file(dst, "inputs", INPUTS_DIR, md5=md5_val, sha256=sha256_val)
            return dst
        if os.path.isfile(dst):
            stem = Path(fname).stem
            ext = Path(fname).suffix
            ts = datetime.now().strftime("%H%M%S")
            dst = os.path.join(target_dir, f"{stem}_{ts}{ext}")
        shutil.copy2(src_path, dst)
        ASSET_DB.register_file(dst, "inputs", INPUTS_DIR, md5=md5_val, sha256=sha256_val)
        return dst
    except OSError:
        return None


def resolve_output_dir(folder_name: str) -> str:
    cleaned = (folder_name or ".").strip().strip("/\\")
    if not cleaned or cleaned == ".":
        os.makedirs(OUTPUTS_DIR, exist_ok=True)
        return OUTPUTS_DIR
    parts = [sanitize_name(p) for p in cleaned.replace("\\", "/").split("/") if p.strip()]
    out_dir = os.path.join(OUTPUTS_DIR, *parts)
    os.makedirs(out_dir, exist_ok=True)
    return out_dir


def render_topbar_html() -> str:
    n_heads = len(scan_assets(HEADS_DIR))
    n_inputs = len(scan_assets(INPUTS_DIR))
    n_outputs = len(scan_assets(OUTPUTS_DIR))
    return f"""
    <div class="studio-topbar-left">
      <div class="studio-brand">
        <h1>Roop AIGC Studio</h1>
        <span>AI 人物克隆 · 实时进度 · 资产库</span>
      </div>
      <div class="studio-pills">
        <span class="studio-pill">👤 人物 {n_heads}</span>
        <span class="studio-pill">🎞️ 素材 {n_inputs}</span>
        <span class="studio-pill">🎬 产物 {n_outputs}</span>
      </div>
    </div>
    """


# ---------------------------------------------------------------------------
# Roop Subprocess Runner with Real-Time Stage + Frame Progress
# ---------------------------------------------------------------------------

def collect_source_images(head_image_fp, extra_head_files) -> List[str]:
    paths: List[str] = []
    if head_image_fp and isinstance(head_image_fp, str) and os.path.isfile(head_image_fp):
        paths.append(head_image_fp)
    for item in extra_head_files or []:
        fp = item if isinstance(item, str) else getattr(item, "name", None)
        if fp and os.path.isfile(fp) and fp not in paths:
            paths.append(fp)
    return paths


def render_multi_head_status(head_image_fp, extra_head_files) -> str:
    sources = collect_source_images(head_image_fp, extra_head_files)
    if len(sources) > 1:
        return f"🧬 **平均脸融合已启用**：共 **{len(sources)}** 张参考图（均值 + L2 Norm）"
    if len(sources) == 1:
        return "当前：单图模式（展开上方可追加多张同人物参考图求平均脸）"
    return "请上传主头像或追加多张参考图"


def build_roop_cmd(
    head_image_fp: str,
    target_fp: str,
    output_fp: str,
    use_enhancer: bool,
    face_sim_dist: float,
    threads: int,
    skip_nonswap_frame: bool = False,
    use_many_faces: bool = False,
    keep_fps: bool = True,
    source_paths: Optional[List[str]] = None,
):
    processors = ["face_swapper", "face_enhancer"] if use_enhancer else ["face_swapper"]
    all_sources = [p for p in (source_paths or []) if p] or [head_image_fp]
    cmd = [
        sys.executable,
        "-u",
        "run.py",
        "--execution-provider", EXECUTION_PROVIDER,
        "-s", all_sources[0],
        "-t", target_fp,
        "-o", output_fp,
        "--similar-face-distance", str(face_sim_dist),
        "--execution-threads", str(int(threads)),
        "--temp-frame-format", "jpg",
        "--temp-frame-quality", "0",
        "--output-video-encoder", DEFAULT_VIDEO_ENCODER,
        "--frame-processor", *processors,
    ]
    if len(all_sources) > 1:
        cmd.extend(["--sources", *all_sources])
    if keep_fps:
        cmd.append("--keep-fps")
    if skip_nonswap_frame:
        cmd.append("--skip_nonswap_frame")
    if use_many_faces:
        cmd.append("--many-faces")
    return cmd


def run_roop(cmd, use_enhancer: bool = False, progress_cb=None, proc_cb=None) -> Tuple[int, str]:
    print("executing cmd:", " ".join(cmd), flush=True)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=env,
    )
    if proc_cb:
        proc_cb(proc)

    stage = "init"
    streaming_mode = False
    if use_enhancer:
        swap_range = (0.05, 0.35)
        enh_range = (0.35, 0.92)
        total_steps = 5
    else:
        swap_range = (0.10, 0.90)
        enh_range = (0.90, 0.90)
        total_steps = 4

    last_emit = 0.0

    def emit(frac: float, desc: str, force: bool = False):
        nonlocal last_emit
        if not progress_cb:
            return
        now = time.monotonic()
        if force or (now - last_emit >= 0.3):
            progress_cb(min(max(frac, 0.0), 1.0), desc)
            last_emit = now

    emit(0.02, "准备中：加载模型并校验源人脸...", force=True)

    log_lines = []
    buf = ""
    fd = proc.stdout.fileno()

    while True:
        chunk = os.read(fd, 1024)
        if not chunk:
            break
        text = chunk.decode("utf-8", errors="replace")
        buf += text
        parts = re.split(r"[\r\n]", buf)
        buf = parts.pop()

        for raw_line in parts:
            line = raw_line.strip()
            if not line:
                continue

            if not line.startswith("Processing:"):
                log_lines.append(line)
                print(line, flush=True)

            if "[ROOP.PIPELINE] Streaming" in line:
                streaming_mode = True
                stage = "stream"
                emit(0.05, "流水线并行处理中（解码 → GPU换脸 → NVENC编码）...", force=True)
            elif "Extracting frames" in line:
                stage = "extract"
                emit(0.05, f"步骤 1/{total_steps}: 正在抽帧 (ffmpeg)...", force=True)
            elif "[ROOP.FACE-SWAPPER] Progressing" in line and not streaming_mode:
                stage = "swap"
                emit(swap_range[0], f"步骤 2/{total_steps}: 正在逐帧换脸...", force=True)
            elif "[ROOP.FACE-ENHANCER] Progressing" in line and not streaming_mode:
                stage = "enhance"
                emit(enh_range[0], f"步骤 3/{total_steps}: 正在逐帧面部增强 (GFPGAN)...", force=True)
            elif "Creating video" in line:
                stage = "encode"
                step_idx = 4 if use_enhancer else 3
                emit(0.92 if use_enhancer else 0.90, f"步骤 {step_idx}/{total_steps}: 正在合成视频 (ffmpeg)...", force=True)
            elif "Restoring audio" in line or "Skipping audio" in line:
                stage = "audio"
                emit(0.97, "最后一步：正在合并原视频音轨...", force=True)
            elif "Cleaning temporary resources" in line:
                stage = "clean"
                emit(0.99, "正在清理临时文件...", force=True)
            elif line.startswith("Processing:") and stage in ("stream", "swap", "enhance"):
                m = TQDM_RE.search(line)
                if m:
                    cur, tot = int(m.group(1)), max(int(m.group(2)), 1)
                    ratio = cur / tot
                    timing = m.group(3).strip()
                    rate = (m.group(4) or "").strip()
                    rate_str = f" · {rate}" if rate else ""
                    if stage == "stream":
                        frac = 0.05 + 0.91 * ratio
                        desc = f"流水线并行中 {cur}/{tot} 帧 ({ratio * 100:.1f}%) [{timing}{rate_str}]"
                    elif stage == "swap":
                        frac = swap_range[0] + (swap_range[1] - swap_range[0]) * ratio
                        desc = f"步骤 2/{total_steps}: 换脸中 {cur}/{tot} 帧 ({ratio * 100:.1f}%) [{timing}{rate_str}]"
                    else:
                        frac = enh_range[0] + (enh_range[1] - enh_range[0]) * ratio
                        desc = f"步骤 3/{total_steps}: 面部增强中 {cur}/{tot} 帧 ({ratio * 100:.1f}%) [{timing}{rate_str}]"
                    emit(frac, desc)

    if buf.strip():
        log_lines.append(buf.strip())
        print(buf.strip(), flush=True)

    returncode = proc.wait()
    if returncode == 0:
        emit(1.0, "处理完成！", force=True)
    return returncode, "\n".join(log_lines)


# ---------------------------------------------------------------------------
# Background FIFO Job Queue Manager (Append-while-running Batch Processing)
# ---------------------------------------------------------------------------

QUEUE_STAGING_DIR = os.path.join(INPUTS_DIR, ".queue_staging")
os.makedirs(QUEUE_STAGING_DIR, exist_ok=True)


class BatchQueueManager:
    RETENTION_SECONDS = 24 * 3600

    def __init__(self):
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._jobs: List[Dict] = []
        self._seq = 0
        self._worker_started = False
        self._last_done_files: List[str] = []
        self._active_proc: Optional[subprocess.Popen] = None
        self._active_job_id: Optional[str] = None

    def ensure_worker(self):
        with self._lock:
            if self._worker_started:
                return
            self._worker_started = True
        threading.Thread(target=self._worker_loop, daemon=True).start()

    def _stage_file(self, src_fp: str, job_dir: str, prefix: str = "") -> str:
        os.makedirs(job_dir, exist_ok=True)
        base = os.path.basename(src_fp)
        dst = os.path.join(job_dir, f"{prefix}{base}")
        if os.path.abspath(src_fp) != os.path.abspath(dst):
            shutil.copy2(src_fp, dst)
        return dst

    def enqueue(
        self,
        source_paths: List[str],
        media_paths: List[str],
        output_folder: str,
        auto_archive_input: bool,
        use_enhancer: bool,
        skip_nonswap_frame: bool,
        use_many_faces: bool,
        keep_fps: bool,
        face_sim_dist: float,
        threads: int,
        source_tab: str = "批量",
    ) -> Tuple[int, int, List[str]]:
        self.ensure_worker()
        out_dir = resolve_output_dir(output_folder)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        head_base = Path(source_paths[0]).stem
        head_stem = head_base + (f"_avg{len(source_paths)}" if len(source_paths) > 1 else "")
        head_label = f"{head_base} (平均{len(source_paths)}张)" if len(source_paths) > 1 else head_base

        added = 0
        skipped = 0
        added_ids: List[str] = []
        with self._lock:
            for mpath in media_paths:
                if not mpath or not os.path.isfile(mpath):
                    skipped += 1
                    continue
                ext = Path(mpath).suffix.lower()
                if ext not in IMAGE_EXTS and ext not in VIDEO_EXTS:
                    skipped += 1
                    continue

                if auto_archive_input:
                    archive_uploaded_input(mpath)

                self._seq += 1
                job_id = f"#{self._seq}"
                job_stage_dir = os.path.join(QUEUE_STAGING_DIR, f"job_{self._seq}_{ts}")
                staged_sources = [self._stage_file(sp, job_stage_dir, f"src{i}_") for i, sp in enumerate(source_paths)]
                staged_target = self._stage_file(mpath, job_stage_dir, "tgt_")

                mname = os.path.basename(mpath)
                target_stem = Path(mpath).stem
                if ext in IMAGE_EXTS:
                    kind = "图片"
                    output_fp = os.path.join(out_dir, f"{head_stem}_{target_stem}_{ts}_{self._seq}_swap.jpeg")
                    cmd = build_roop_cmd(
                        head_image_fp=staged_sources[0],
                        target_fp=staged_target,
                        output_fp=output_fp,
                        use_enhancer=use_enhancer,
                        face_sim_dist=face_sim_dist,
                        threads=threads,
                        skip_nonswap_frame=False,
                        use_many_faces=use_many_faces,
                        keep_fps=False,
                        source_paths=staged_sources,
                    )
                else:
                    kind = "视频"
                    output_fp = os.path.join(out_dir, f"{head_stem}_{target_stem}_{ts}_{self._seq}_swap.mp4")
                    cmd = build_roop_cmd(
                        head_image_fp=staged_sources[0],
                        target_fp=staged_target,
                        output_fp=output_fp,
                        use_enhancer=use_enhancer,
                        face_sim_dist=face_sim_dist,
                        threads=threads,
                        skip_nonswap_frame=skip_nonswap_frame,
                        use_many_faces=use_many_faces,
                        keep_fps=keep_fps,
                        source_paths=staged_sources,
                    )

                self._jobs.append({
                    "id": job_id,
                    "filename": mname,
                    "kind": kind,
                    "source_tab": source_tab,
                    "head_label": head_label,
                    "status": "⏳ 排队中",
                    "progress": "等待执行",
                    "pct": 0.0,
                    "elapsed": "-",
                    "output_fp": output_fp,
                    "stage_dir": job_stage_dir,
                    "cmd": cmd,
                    "use_enhancer": use_enhancer,
                    "cancelled": False,
                    "done_ok": False,
                    "finished_at": None,
                    "log_tail": "",
                })
                added += 1
                added_ids.append(job_id)

        if added > 0:
            self._event.set()
        return added, skipped, added_ids

    def _next_pending_job(self) -> Optional[Dict]:
        with self._lock:
            for job in self._jobs:
                if job["status"] == "⏳ 排队中" and not job["cancelled"]:
                    job["status"] = "🚀 处理中"
                    job["progress"] = "准备启动..."
                    job["pct"] = 2.0
                    self._active_job_id = job["id"]
                    return job
        return None

    def _worker_loop(self):
        while True:
            job = self._next_pending_job()
            if job is None:
                self._event.clear()
                self._event.wait(timeout=2.0)
                continue

            t0 = time.monotonic()

            def _cb(frac: float, desc: str, j=job, start_t=t0):
                with self._lock:
                    if not j["cancelled"]:
                        j["pct"] = round(min(max(frac * 100.0, 0.0), 100.0), 1)
                        j["progress"] = desc
                        j["elapsed"] = f"{time.monotonic() - start_t:.0f}s"

            def _on_proc(proc: subprocess.Popen):
                with self._lock:
                    self._active_proc = proc

            try:
                code, log_text = run_roop(
                    job["cmd"],
                    use_enhancer=job["use_enhancer"],
                    progress_cb=_cb,
                    proc_cb=_on_proc,
                )
                elapsed_s = f"{time.monotonic() - t0:.1f}s"
                with self._lock:
                    job["elapsed"] = elapsed_s
                    job["finished_at"] = time.time()
                    job["log_tail"] = log_text[-2000:] if log_text else ""
                    if job["cancelled"]:
                        job["status"] = "🚫 已取消"
                        job["progress"] = "用户中止"
                    elif code == 0 and os.path.isfile(job["output_fp"]):
                        job["status"] = "✅ 已完成"
                        job["pct"] = 100.0
                        job["progress"] = os.path.relpath(job["output_fp"], OUTPUTS_DIR)
                        job["done_ok"] = True
                        try:
                            ASSET_DB.register_file(job["output_fp"], "outputs", OUTPUTS_DIR)
                        except Exception:
                            pass
                    else:
                        tail = (log_text.splitlines()[-1] if log_text else f"exit={code}")[:90]
                        job["status"] = "❌ 失败"
                        job["progress"] = tail
            except Exception as exc:
                with self._lock:
                    job["elapsed"] = f"{time.monotonic() - t0:.1f}s"
                    job["finished_at"] = time.time()
                    job["status"] = "🚫 已取消" if job["cancelled"] else "❌ 失败"
                    job["progress"] = "用户中止" if job["cancelled"] else str(exc)[:90]
            finally:
                with self._lock:
                    self._active_proc = None
                    self._active_job_id = None
                try:
                    shutil.rmtree(job["stage_dir"], ignore_errors=True)
                except Exception:
                    pass

    def cancel_job(self, job_id: str) -> str:
        proc_to_kill = None
        msg = "未找到该任务"
        with self._lock:
            for job in self._jobs:
                if job["id"] == job_id:
                    if job["status"] == "⏳ 排队中":
                        job["cancelled"] = True
                        job["status"] = "🚫 已取消"
                        job["progress"] = "用户取消"
                        job["finished_at"] = time.time()
                        try:
                            shutil.rmtree(job["stage_dir"], ignore_errors=True)
                        except Exception:
                            pass
                        msg = f"已取消排队任务 {job_id}"
                    elif job["status"] == "🚀 处理中":
                        job["cancelled"] = True
                        job["progress"] = "正在中止..."
                        if self._active_job_id == job_id and self._active_proc is not None:
                            proc_to_kill = self._active_proc
                        msg = f"正在中止任务 {job_id}"
                    else:
                        msg = f"任务 {job_id} 已结束"
                    break
        if proc_to_kill is not None:
            try:
                proc_to_kill.terminate()
            except Exception:
                pass
        return msg

    def move_job(self, job_id: str, direction: str) -> bool:
        with self._lock:
            pending_indices = [i for i, j in enumerate(self._jobs) if j["status"] == "⏳ 排队中"]
            pos = None
            for idx_in_p, list_idx in enumerate(pending_indices):
                if self._jobs[list_idx]["id"] == job_id:
                    pos = idx_in_p
                    break
            if pos is None:
                return False
            swap_pos = pos - 1 if direction == "up" else pos + 1
            if swap_pos < 0 or swap_pos >= len(pending_indices):
                return False
            i1, i2 = pending_indices[pos], pending_indices[swap_pos]
            self._jobs[i1], self._jobs[i2] = self._jobs[i2], self._jobs[i1]
            return True

    def reorder_job(self, src_id: str, dst_id: str) -> bool:
        if not src_id or not dst_id or src_id == dst_id:
            return False
        with self._lock:
            src_idx = next((i for i, j in enumerate(self._jobs) if j["id"] == src_id and j["status"] == "⏳ 排队中"), None)
            dst_idx = next((i for i, j in enumerate(self._jobs) if j["id"] == dst_id and j["status"] == "⏳ 排队中"), None)
            if src_idx is None or dst_idx is None:
                return False
            item = self._jobs.pop(src_idx)
            self._jobs.insert(dst_idx, item)
            return True

    def cancel_pending(self) -> int:
        cnt = 0
        now = time.time()
        with self._lock:
            for job in self._jobs:
                if job["status"] == "⏳ 排队中":
                    job["cancelled"] = True
                    job["status"] = "🚫 已取消"
                    job["progress"] = "用户取消"
                    job["finished_at"] = now
                    try:
                        shutil.rmtree(job["stage_dir"], ignore_errors=True)
                    except Exception:
                        pass
                    cnt += 1
        return cnt

    def clear_finished(self) -> int:
        with self._lock:
            before = len(self._jobs)
            self._jobs = [j for j in self._jobs if j["status"] in ("⏳ 排队中", "🚀 处理中")]
            return before - len(self._jobs)

    def get_job(self, job_id: Optional[str]) -> Optional[Dict]:
        if not job_id:
            return None
        with self._lock:
            for j in self._jobs:
                if j["id"] == job_id:
                    return dict(j)
        return None

    def pack_completed_zip(self) -> Optional[str]:
        now = time.time()
        with self._lock:
            files = [
                j["output_fp"]
                for j in self._jobs
                if j["done_ok"]
                and os.path.isfile(j["output_fp"])
                and (j["finished_at"] is None or now - j["finished_at"] <= self.RETENTION_SECONDS)
            ]
        if not files:
            return None
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        zip_path = os.path.join(OUTPUTS_DIR, f"queue_batch_{ts}.zip")
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as zf:
            for fp in files:
                zf.write(fp, arcname=os.path.basename(fp))
        return zip_path

    def _visible_jobs_locked(self) -> List[Dict]:
        now = time.time()
        return [
            j for j in self._jobs
            if j["finished_at"] is None or (now - j["finished_at"] <= self.RETENTION_SECONDS)
        ]

    def get_pill_label(self, is_open: bool = False) -> str:
        arrow = "▴" if is_open else "▾"
        with self._lock:
            vis = self._visible_jobs_locked()
            n_run = sum(1 for j in vis if j["status"] == "🚀 处理中")
            n_wait = sum(1 for j in vis if j["status"] == "⏳ 排队中")
            n_ok = sum(1 for j in vis if j["status"] == "✅ 已完成")
        active = n_run + n_wait
        if active > 0:
            return f"📋 执行中 ({active}) {arrow}"
        if n_ok > 0:
            return f"📋 执行中 · 已完成 {n_ok} {arrow}"
        return f"📋 执行中 (0) {arrow}"

    def render_drawer_html(self) -> str:
        with self._lock:
            vis = self._visible_jobs_locked()
            running = [j for j in vis if j["status"] == "🚀 处理中"]
            pending = [j for j in vis if j["status"] == "⏳ 排队中"]
            finished = [j for j in vis if j["status"] not in ("🚀 处理中", "⏳ 排队中")]
            finished.sort(key=lambda x: x.get("finished_at") or 0, reverse=True)
            ordered = running + pending + finished

        n_run, n_wait, n_done = len(running), len(pending), sum(1 for j in finished if j["done_ok"])
        items_html = []

        for j in ordered:
            jid = html_lib.escape(j["id"])
            fname = html_lib.escape(j["filename"])
            head_lbl = html_lib.escape(j["head_label"])
            kind = html_lib.escape(j["kind"])
            stab = html_lib.escape(j.get("source_tab", ""))
            status = j["status"]
            prog = html_lib.escape(j["progress"])
            elapsed = html_lib.escape(j["elapsed"])

            if status == "🚀 处理中":
                pct = j.get("pct", 0.0)
                items_html.append(f"""
                <div class="qd-item running" data-job-id="{jid}">
                  <div class="qd-left">
                    <div class="qd-info">
                      <div class="qd-name-row">
                        <span class="qd-id">{jid}</span>
                        <span class="qd-filename" title="{fname}">{fname}</span>
                        <span class="qd-meta">🚀 处理中 · {kind} · {head_lbl} · {elapsed}</span>
                      </div>
                      <div class="qd-prog-text">{pct:.0f}% · {prog}</div>
                      <div class="qd-bar-bg"><div class="qd-bar-fill" style="width:{pct:.1f}%"></div></div>
                    </div>
                  </div>
                  <div class="qd-actions">
                    <button type="button" class="qd-btn danger" data-q-action="cancel" data-job-id="{jid}">⏹ 中止</button>
                  </div>
                </div>""")
            elif status == "⏳ 排队中":
                items_html.append(f"""
                <div class="qd-item pending" draggable="true" data-job-id="{jid}">
                  <div class="qd-left">
                    <span class="qd-handle" title="拖拽调整顺序">⋮⋮</span>
                    <div class="qd-info">
                      <div class="qd-name-row">
                        <span class="qd-id">{jid}</span>
                        <span class="qd-filename" title="{fname}">{fname}</span>
                        <span class="qd-meta">⏳ 排队中 · {kind} · {head_lbl} · 来自{stab}</span>
                      </div>
                      <div class="qd-prog-text">可拖动此行调整顺序，或使用右侧按钮</div>
                    </div>
                  </div>
                  <div class="qd-actions">
                    <button type="button" class="qd-btn" data-q-action="up" data-job-id="{jid}" title="上移">↑</button>
                    <button type="button" class="qd-btn" data-q-action="down" data-job-id="{jid}" title="下移">↓</button>
                    <button type="button" class="qd-btn danger" data-q-action="cancel" data-job-id="{jid}">✕ 取消</button>
                  </div>
                </div>""")
            elif status == "✅ 已完成" and j["done_ok"] and os.path.isfile(j["output_fp"]):
                encoded_path = urllib.parse.quote(j["output_fp"], safe="/")
                dl_name = html_lib.escape(os.path.basename(j["output_fp"]))
                items_html.append(f"""
                <div class="qd-item done" data-job-id="{jid}">
                  <div class="qd-left">
                    <div class="qd-info">
                      <div class="qd-name-row">
                        <span class="qd-id">{jid}</span>
                        <span class="qd-filename" title="{fname}">{fname}</span>
                        <span class="qd-meta">✅ 已完成 · {kind} · {head_lbl} · 耗时 {elapsed}</span>
                      </div>
                      <div class="qd-prog-text">{prog}</div>
                    </div>
                  </div>
                  <div class="qd-actions">
                    <a class="qd-btn download" href="/gradio_api/file={encoded_path}" download="{dl_name}">⬇️ 下载</a>
                  </div>
                </div>""")
            else:
                items_html.append(f"""
                <div class="qd-item ended" data-job-id="{jid}">
                  <div class="qd-left">
                    <div class="qd-info">
                      <div class="qd-name-row">
                        <span class="qd-id">{jid}</span>
                        <span class="qd-filename" title="{fname}">{fname}</span>
                        <span class="qd-meta">{html_lib.escape(status)} · {kind} · {elapsed}</span>
                      </div>
                      <div class="qd-prog-text">{prog}</div>
                    </div>
                  </div>
                </div>""")

        body_html = "".join(items_html) if items_html else '<div class="qd-empty">当前没有执行中或 24 小时内完成的任务</div>'
        return f"""
        <div class="queue-drawer">
          <div class="qd-header">
            <div>
              <span class="qd-title">📋 全局任务队列</span>
              <span class="qd-sub">（单文件与批量任务统一调度 · 处理中 {n_run} · 排队 {n_wait} · 24h已完成 {n_done}）</span>
            </div>
            <div class="qd-actions">
              <button type="button" class="qd-btn" data-q-action="clear_finished" data-job-id="">🧹 清理已结束</button>
              <button type="button" class="qd-btn danger" data-q-action="cancel_all" data-job-id="">⏹ 取消全部排队</button>
            </div>
          </div>
          <div class="qd-list">{body_html}</div>
          <div class="qd-footer">
            <span>💡 仅显示近 24 小时内的任务记录，完成超过 24 小时的产物请前往「🗂️ 资产库」查找。</span>
            <span>支持拖拽 ⋮⋮ 调整排队顺序</span>
          </div>
        </div>
        """

    def snapshot(self) -> Tuple[str, List[List[str]], List[str]]:
        with self._lock:
            vis = self._visible_jobs_locked()
            n_run = sum(1 for j in vis if j["status"] == "🚀 处理中")
            n_wait = sum(1 for j in vis if j["status"] == "⏳ 排队中")
            n_ok = sum(1 for j in vis if j["status"] == "✅ 已完成")
            n_fail = sum(1 for j in vis if j["status"] == "❌ 失败")
            summary = (
                f"队列总览（近 24 小时）：🚀 处理中 **{n_run}** · ⏳ 排队中 **{n_wait}** · "
                f"✅ 已完成 **{n_ok}** · ❌ 失败 **{n_fail}**（支持在右上角「执行中」面板拖拽改序 / 取消 / 下载）"
            )
            rows = [
                [j["id"], j["filename"], j["kind"], j["head_label"], j["status"], j["progress"], j["elapsed"]]
                for j in reversed(vis)
            ]
            done_files = [j["output_fp"] for j in vis if j["done_ok"] and os.path.isfile(j["output_fp"])]
        return summary, rows, done_files


BATCH_QUEUE = BatchQueueManager()

QUEUE_JS_HEAD = """
<script>
(function() {
  if (window.__roopQueueBound) return;
  window.__roopQueueBound = true;
  let draggedJobId = null;
  window.__openPopoverId = null;
  let pendingHashResolve = null;

  function setInputVal(selector, val) {
    const box = document.querySelector(selector);
    if (!box) return false;
    const setter = Object.getOwnPropertyDescriptor(
      box.tagName === 'TEXTAREA' ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype,
      'value'
    ).set;
    setter.call(box, val);
    box.dispatchEvent(new Event('input', { bubbles: true }));
    return true;
  }

  function applyPopoverState() {
    const q = document.getElementById('queue_popover_wrap');
    const t = document.getElementById('telemetry_popover_wrap');
    if (q) q.classList.toggle('popover-open', window.__openPopoverId === 'queue_popover_wrap');
    if (t) t.classList.toggle('popover-open', window.__openPopoverId === 'telemetry_popover_wrap');
  }

  function togglePopover(targetId) {
    window.__openPopoverId = (window.__openPopoverId === targetId) ? null : targetId;
    applyPopoverState();
  }

  // Guard popover-open class across Gradio 4s timer re-renders
  const popObserver = new MutationObserver(() => {
    if (window.__openPopoverId) applyPopoverState();
  });
  window.addEventListener('DOMContentLoaded', () => {
    popObserver.observe(document.body, { attributes: true, subtree: true, attributeFilter: ['class'] });
  });

  function dispatchQueueAction(payload) {
    const btn = document.querySelector('#queue_action_trigger');
    if (!btn) return;
    if (setInputVal('#queue_action_bridge textarea, #queue_action_bridge input', JSON.stringify({ ...payload, ts: Date.now() }))) {
      setTimeout(() => btn.click(), 20);
    }
  }

  // Browser-side hardware-accelerated SHA-256 instant upload check
  async function sha256Hex(file) {
    if (!window.crypto || !window.crypto.subtle || file.size > 500 * 1024 * 1024) return '';
    const buf = await file.arrayBuffer();
    const hashBuf = await window.crypto.subtle.digest('SHA-256', buf);
    return Array.from(new Uint8Array(hashBuf)).map(b => b.toString(16).padStart(2, '0')).join('');
  }

  function checkHashesRemote(items) {
    return new Promise((resolve) => {
      const reqId = 'h_' + Date.now() + '_' + Math.random().toString(36).slice(2, 7);
      const resBox = document.querySelector('#hash_check_res textarea, #hash_check_res input');
      const btn = document.querySelector('#hash_check_btn');
      if (!resBox || !btn) return resolve(null);

      let done = false;
      const poll = setInterval(() => {
        try {
          const parsed = JSON.parse(resBox.value || '{}');
          if (parsed.req_id === reqId) {
            done = true;
            clearInterval(poll);
            resolve(parsed.results || []);
          }
        } catch (_) {}
      }, 60);
      setTimeout(() => {
        if (!done) { clearInterval(poll); resolve(null); }
      }, 10000);

      setInputVal('#hash_check_req textarea, #hash_check_req input', JSON.stringify({ req_id: reqId, items }));
      setTimeout(() => btn.click(), 20);
    });
  }

  async function uploadSingleFileToGradio(file) {
    const fd = new FormData();
    fd.append('files', file, file.name);
    const resp = await fetch('/gradio_api/upload', { method: 'POST', body: fd });
    if (!resp.ok) throw new Error('HTTP ' + resp.status);
    const paths = await resp.json();
    return Array.isArray(paths) && paths.length ? paths[0] : null;
  }

  async function handleInstantFiles(fileList, mode, dzEl) {
    const files = Array.from(fileList || []);
    if (!files.length) return;
    const statusEl = dzEl ? dzEl.querySelector('.dz-status') : null;
    const setStatus = (txt, isHit) => {
      if (!statusEl) return;
      statusEl.textContent = txt;
      statusEl.classList.toggle('hit', !!isHit);
    };

    try {
      setStatus(`🔍 正在本地校验 ${files.length} 个文件的指纹 (SHA-256)...`, false);
      const metas = [];
      for (const f of files) {
        const h = await sha256Hex(f);
        metas.push({ name: f.name, size: f.size, sha256: h });
      }

      const checkRes = await checkHashesRemote(metas);
      const finalPaths = [];
      let hitCount = 0;
      let savedBytes = 0;
      let uploadCount = 0;

      for (let i = 0; i < files.length; i++) {
        const f = files[i];
        const r = checkRes && checkRes[i];
        if (r && r.hit && r.abs_path) {
          hitCount++;
          savedBytes += f.size;
          finalPaths.push(r.abs_path);
        } else {
          uploadCount++;
          setStatus(`⬆️ 正在上传新文件 (${uploadCount})：${f.name} (${(f.size / 1048576).toFixed(1)} MB)...`, false);
          const upPath = await uploadSingleFileToGradio(f);
          if (upPath) finalPaths.push(upPath);
        }
      }

      if (!finalPaths.length) {
        setStatus('❌ 没有可用文件', false);
        return;
      }

      const savedMB = (savedBytes / 1048576).toFixed(1);
      if (hitCount > 0 && uploadCount === 0) {
        setStatus(`⚡ 秒传命中 ${hitCount} 个文件（直接复用云端已有文件，省去 ${savedMB} MB 上传）`, true);
      } else if (hitCount > 0) {
        setStatus(`⚡ 秒传 ${hitCount} 个（省 ${savedMB} MB）+ 新上传 ${uploadCount} 个`, true);
      } else {
        setStatus(`✅ 已上传 ${uploadCount} 个新文件并写入 MD5 索引`, false);
      }

      const commitBtn = document.querySelector('#instant_commit_btn');
      if (commitBtn) {
        setInputVal('#instant_commit_req textarea, #instant_commit_req input', JSON.stringify({
          mode,
          paths: finalPaths,
          hit_count: hitCount,
          saved_mb: savedMB,
          ts: Date.now()
        }));
        setTimeout(() => commitBtn.click(), 25);
      }
    } catch (err) {
      setStatus('❌ 上传校验失败: ' + err.message, false);
    }
  }

  document.addEventListener('click', function(e) {
    if (e.target.closest('#btn_queue_pill')) {
      e.preventDefault();
      e.stopPropagation();
      togglePopover('queue_popover_wrap');
      return;
    }
    if (e.target.closest('#btn_monitor_pill')) {
      e.preventDefault();
      e.stopPropagation();
      togglePopover('telemetry_popover_wrap');
      return;
    }

    const dz = e.target.closest('.instant-dropzone');
    if (dz) {
      const mode = dz.getAttribute('data-mode') || 'single';
      const inp = document.createElement('input');
      inp.type = 'file';
      inp.accept = 'image/*,video/*';
      inp.multiple = (mode === 'batch');
      inp.onchange = () => handleInstantFiles(inp.files, mode, dz);
      inp.click();
      return;
    }

    const btn = e.target.closest('[data-q-action]');
    if (btn) {
      e.preventDefault();
      e.stopPropagation();
      dispatchQueueAction({
        action: btn.getAttribute('data-q-action'),
        job_id: btn.getAttribute('data-job-id') || ''
      });
      return;
    }

    if (!e.target.closest('#queue_popover_wrap') && !e.target.closest('#telemetry_popover_wrap')) {
      if (window.__openPopoverId) {
        window.__openPopoverId = null;
        applyPopoverState();
      }
    }
  }, true);

  document.addEventListener('dragover', function(e) {
    const dz = e.target.closest('.instant-dropzone');
    if (dz) {
      e.preventDefault();
      dz.classList.add('dz-over');
      return;
    }
    const item = e.target.closest('.qd-item.pending[draggable="true"]');
    if (!item || !draggedJobId) return;
    e.preventDefault();
    item.classList.add('drag-over');
  });

  document.addEventListener('dragleave', function(e) {
    const dz = e.target.closest('.instant-dropzone');
    if (dz) dz.classList.remove('dz-over');
    const item = e.target.closest('.qd-item.pending[draggable="true"]');
    if (item) item.classList.remove('drag-over');
  });

  document.addEventListener('drop', function(e) {
    const dz = e.target.closest('.instant-dropzone');
    if (dz && e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length) {
      e.preventDefault();
      dz.classList.remove('dz-over');
      handleInstantFiles(e.dataTransfer.files, dz.getAttribute('data-mode') || 'single', dz);
      return;
    }
    const item = e.target.closest('.qd-item.pending[draggable="true"]');
    if (!item || !draggedJobId) return;
    e.preventDefault();
    item.classList.remove('drag-over');
    const targetId = item.getAttribute('data-job-id');
    if (targetId && targetId !== draggedJobId) {
      dispatchQueueAction({ action: 'reorder', job_id: draggedJobId, target_id: targetId });
    }
    draggedJobId = null;
  });

  document.addEventListener('dragstart', function(e) {
    const item = e.target.closest('.qd-item.pending[draggable="true"]');
    if (!item) return;
    draggedJobId = item.getAttribute('data-job-id');
    e.dataTransfer.effectAllowed = 'move';
    e.dataTransfer.setData('text/plain', draggedJobId);
  });
})();
</script>
"""


def handle_hash_check_bridge(req_str: str) -> str:
    try:
        data = json.loads(req_str or "{}")
    except Exception:
        return json.dumps({"req_id": "", "results": []})
    req_id = data.get("req_id", "")
    items = data.get("items", []) or []
    results = []
    for it in items:
        sha = (it.get("sha256") or "").strip().lower()
        hit = ASSET_DB.find_by_hash(sha256=sha) if sha else None
        if hit and os.path.isfile(hit["abs_path"]):
            results.append({"hit": True, "abs_path": hit["abs_path"], "rel_path": hit["rel_path"]})
        else:
            results.append({"hit": False})
    return json.dumps({"req_id": req_id, "results": results}, ensure_ascii=False)


def handle_instant_commit(
    req_str: str,
    head_image_fp,
    extra_head_files,
    output_folder,
    auto_archive_input,
    use_enhancer,
    skip_nonswap_frame,
    use_many_faces,
    keep_fps,
    face_sim_dist,
    threads,
):
    try:
        data = json.loads(req_str or "{}")
    except Exception:
        data = {}
    mode = data.get("mode", "single")
    paths = [p for p in (data.get("paths") or []) if p and os.path.isfile(p)]
    hit_count = int(data.get("hit_count", 0))
    saved_mb = data.get("saved_mb", "0")

    if not paths:
        return (
            gr.update(), gr.update(), gr.update(), gr.update(),
            gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(),
        )

    # Ensure newly uploaded files are archived & indexed in SQLite without duplicates
    resolved_paths = []
    for p in paths:
        if auto_archive_input and not (
            is_within_dir(p, INPUTS_DIR) or is_within_dir(p, OUTPUTS_DIR) or is_within_dir(p, HEADS_DIR)
        ):
            archived = archive_uploaded_input(p)
            resolved_paths.append(archived or p)
        else:
            resolved_paths.append(p)

    if mode == "single":
        fp = resolved_paths[0]
        in_vid, in_img, in_hint = preview_single_input(fp)
        if hit_count > 0:
            in_hint = f"⚡ **秒传命中**（省去 {saved_mb} MB 上传）· " + in_hint
            gr.Info(f"⚡ 秒传命中！已复用云端已有文件（省去 {saved_mb} MB 上传）")
        return (
            fp, in_vid, in_img, in_hint,
            gr.update(), gr.update(), gr.update(), render_topbar_html(), gr.update(), gr.update(),
        )

    # mode == "batch": directly enqueue into global FIFO queue
    source_paths = collect_source_images(head_image_fp, extra_head_files)
    if not source_paths:
        gr.Warning("请先在左侧选择或上传 AI 人物头像，再向批量队列追加文件")
        return (
            gr.update(), gr.update(), gr.update(), gr.update(),
            gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(),
        )

    added, skipped, _ = BATCH_QUEUE.enqueue(
        source_paths=source_paths,
        media_paths=resolved_paths,
        output_folder=output_folder,
        auto_archive_input=auto_archive_input,
        use_enhancer=use_enhancer,
        skip_nonswap_frame=skip_nonswap_frame,
        use_many_faces=use_many_faces,
        keep_fps=keep_fps,
        face_sim_dist=face_sim_dist,
        threads=threads,
        source_tab="批量(秒传)",
    )
    if added > 0:
        prefix = f"⚡ 秒传 {hit_count} 个（省 {saved_mb} MB）· " if hit_count > 0 else ""
        gr.Info(f"{prefix}已追加 {added} 个任务到全局队列")
    summary, rows, done_files = BATCH_QUEUE.snapshot()
    BATCH_QUEUE._last_done_files = list(done_files)
    return (
        gr.update(), gr.update(), gr.update(), gr.update(),
        summary, rows, done_files, render_topbar_html(),
        gr.update(value=BATCH_QUEUE.get_pill_label(False)),
        BATCH_QUEUE.render_drawer_html(),
    )


def handle_queue_bridge_action(payload_str: str):
    try:
        data = json.loads(payload_str or "{}")
    except Exception:
        data = {}
    action = data.get("action", "")
    job_id = data.get("job_id", "")
    target_id = data.get("target_id", "")

    if action == "cancel" and job_id:
        gr.Info(BATCH_QUEUE.cancel_job(job_id))
    elif action == "up" and job_id:
        BATCH_QUEUE.move_job(job_id, "up")
    elif action == "down" and job_id:
        BATCH_QUEUE.move_job(job_id, "down")
    elif action == "reorder" and job_id and target_id:
        if BATCH_QUEUE.reorder_job(job_id, target_id):
            gr.Info(f"已调整队列顺序：{job_id} → {target_id}")
    elif action == "cancel_all":
        cnt = BATCH_QUEUE.cancel_pending()
        gr.Info(f"已取消 {cnt} 个排队任务" if cnt else "当前无排队任务")
    elif action == "clear_finished":
        cnt = BATCH_QUEUE.clear_finished()
        gr.Info(f"已清理 {cnt} 条已结束记录" if cnt else "无可清理记录")

    summary, rows, done_files = BATCH_QUEUE.snapshot()
    BATCH_QUEUE._last_done_files = list(done_files)
    return (
        gr.update(value=BATCH_QUEUE.get_pill_label(False)),
        BATCH_QUEUE.render_drawer_html(),
        summary,
        rows,
        done_files,
    )


def enqueue_batch_media(
    head_image_fp,
    extra_head_files,
    target_media_files,
    output_folder,
    auto_archive_input,
    use_enhancer,
    skip_nonswap_frame,
    use_many_faces,
    keep_fps,
    face_sim_dist,
    threads,
):
    source_paths = collect_source_images(head_image_fp, extra_head_files)
    if not source_paths:
        raise gr.Error("请先在左侧上传或选择一个 AI 人物头像")
    if not target_media_files:
        raise gr.Error("请先上传至少一个目标图片或视频")

    media_paths = [f if isinstance(f, str) else f.name for f in target_media_files]
    added, skipped, _ = BATCH_QUEUE.enqueue(
        source_paths=source_paths,
        media_paths=media_paths,
        output_folder=output_folder,
        auto_archive_input=auto_archive_input,
        use_enhancer=use_enhancer,
        skip_nonswap_frame=skip_nonswap_frame,
        use_many_faces=use_many_faces,
        keep_fps=keep_fps,
        face_sim_dist=face_sim_dist,
        threads=threads,
        source_tab="批量",
    )
    if added > 0:
        msg = f"已追加 {added} 个任务到全局队列" + (f"（跳过 {skipped} 个不支持格式）" if skipped else "")
        gr.Info(msg)
    else:
        gr.Warning("没有有效文件加入队列（请上传图片或视频）")

    summary, rows, done_files = BATCH_QUEUE.snapshot()
    BATCH_QUEUE._last_done_files = list(done_files)
    return (
        None,
        summary,
        rows,
        done_files,
        render_topbar_html(),
        gr.update(value=BATCH_QUEUE.get_pill_label(False)),
        BATCH_QUEUE.render_drawer_html(),
    )


def enqueue_single_media(
    head_image_fp,
    extra_head_files,
    target_file_obj,
    output_folder,
    auto_archive_input,
    use_enhancer,
    skip_nonswap_frame,
    use_many_faces,
    keep_fps,
    face_sim_dist,
    threads,
):
    source_paths = collect_source_images(head_image_fp, extra_head_files)
    if not source_paths:
        raise gr.Error("请先在左侧上传或选择一个 AI 人物头像")
    if not target_file_obj:
        raise gr.Error("请先上传目标图片或视频")

    target_fp = target_file_obj if isinstance(target_file_obj, str) else target_file_obj.name
    if not target_fp or not os.path.isfile(target_fp):
        raise gr.Error("上传文件无效，请重新上传")

    added, _, ids = BATCH_QUEUE.enqueue(
        source_paths=source_paths,
        media_paths=[target_fp],
        output_folder=output_folder,
        auto_archive_input=auto_archive_input,
        use_enhancer=use_enhancer,
        skip_nonswap_frame=skip_nonswap_frame,
        use_many_faces=use_many_faces,
        keep_fps=keep_fps,
        face_sim_dist=face_sim_dist,
        threads=threads,
        source_tab="单文件",
    )
    if added == 0:
        raise gr.Error("不支持的文件格式，请上传图片或视频")

    jid = ids[0]
    gr.Info(f"已加入全局队列 {jid}！可在右上角「执行中」实时查看进度，本页完成后也会自动显示结果")
    summary, rows, done_files = BATCH_QUEUE.snapshot()
    return (
        jid,
        f"⏳ 已加入全局队列 **{jid}**，正在等待/执行中...（可继续提交其他任务，或点击右上角「📋 执行中」管理队列）",
        render_topbar_html(),
        gr.update(value=BATCH_QUEUE.get_pill_label(False)),
        BATCH_QUEUE.render_drawer_html(),
        summary,
        rows,
    )


def cancel_queue_pending():
    cnt = BATCH_QUEUE.cancel_pending()
    gr.Info(f"已取消 {cnt} 个排队中的任务" if cnt else "当前没有排队中的任务")
    summary, rows, done_files = BATCH_QUEUE.snapshot()
    return summary, rows, done_files


def clear_queue_finished():
    cnt = BATCH_QUEUE.clear_finished()
    gr.Info(f"已清理 {cnt} 条已完成/已结束记录（原产物文件保留在 outputs/）" if cnt else "没有可清理的已结束记录")
    summary, rows, done_files = BATCH_QUEUE.snapshot()
    BATCH_QUEUE._last_done_files = list(done_files)
    return summary, rows, done_files


def zip_queue_completed():
    zp = BATCH_QUEUE.pack_completed_zip()
    if not zp:
        gr.Warning("当前队列还没有已完成的产物文件")
        return None
    gr.Info(f"已打包：{os.path.basename(zp)}")
    return zp


# ---------------------------------------------------------------------------
# Character & Inference Handlers
# ---------------------------------------------------------------------------

def save_head_to_library(head_image_fp, character_name):
    if not head_image_fp or not os.path.isfile(head_image_fp):
        gr.Warning("请先上传一张人物头像图片")
        return gr.update(choices=list_head_choices()), "", render_topbar_html()
    ext = Path(head_image_fp).suffix.lower() or ".png"
    safe_name = sanitize_name(character_name or Path(head_image_fp).stem, fallback="character")
    dst = os.path.join(HEADS_DIR, f"{safe_name}{ext}")
    shutil.copy2(head_image_fp, dst)
    ASSET_DB.register_file(dst, "heads", HEADS_DIR)
    gr.Info(f"已保存到人物库：{os.path.basename(dst)}")
    return gr.update(choices=list_head_choices(), value=dst), "", render_topbar_html()


def on_dropdown_select(selected_path):
    return gr.update(choices=list_head_choices()), selected_path


def refresh_heads():
    choices = list_head_choices()
    gr.Info(f"已刷新（人物库 {len(choices)} 个）")
    return gr.update(choices=choices), gr.update(choices=list_subfolders(OUTPUTS_DIR)), render_topbar_html()


def process_image(
    head_image_fp,
    extra_head_files,
    target_image_fp,
    output_folder,
    auto_archive_input,
    use_enhancer,
    use_many_faces,
    face_sim_dist,
    threads,
    progress=gr.Progress(),
):
    source_paths = collect_source_images(head_image_fp, extra_head_files)
    if not source_paths:
        raise gr.Error("请先在左侧上传或选择一个 AI 人物头像")
    if not target_image_fp:
        raise gr.Error("请先上传目标图片")

    if auto_archive_input:
        archive_uploaded_input(target_image_fp)

    out_dir = resolve_output_dir(output_folder)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    head_stem = Path(source_paths[0]).stem + (f"_avg{len(source_paths)}" if len(source_paths) > 1 else "")
    target_stem = Path(target_image_fp).stem
    output_fp = os.path.join(out_dir, f"{head_stem}_{target_stem}_{ts}_swap.jpeg")

    cmd = build_roop_cmd(
        head_image_fp=source_paths[0],
        target_fp=target_image_fp,
        output_fp=output_fp,
        use_enhancer=use_enhancer,
        face_sim_dist=face_sim_dist,
        threads=threads,
        use_many_faces=use_many_faces,
        keep_fps=False,
        source_paths=source_paths,
    )
    code, log_text = run_roop(
        cmd,
        use_enhancer=use_enhancer,
        progress_cb=lambda frac, desc: progress(frac, desc=desc),
    )
    if code != 0 or not os.path.isfile(output_fp):
        raise gr.Error(f"图片处理失败 (exit={code})，请查看日志")
    gr.Info("图片换脸完成！")
    return output_fp, f"完成: {os.path.relpath(output_fp, OUTPUTS_DIR)}\n\n{log_text[-1500:]}", render_topbar_html()


def process_video(
    head_image_fp,
    extra_head_files,
    target_video_fp,
    output_folder,
    auto_archive_input,
    use_enhancer,
    skip_nonswap_frame,
    use_many_faces,
    keep_fps,
    face_sim_dist,
    threads,
    progress=gr.Progress(),
):
    source_paths = collect_source_images(head_image_fp, extra_head_files)
    if not source_paths:
        raise gr.Error("请先在左侧上传或选择一个 AI 人物头像")
    if not target_video_fp:
        raise gr.Error("请先上传目标视频")

    if auto_archive_input:
        archive_uploaded_input(target_video_fp)

    out_dir = resolve_output_dir(output_folder)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    head_stem = Path(source_paths[0]).stem + (f"_avg{len(source_paths)}" if len(source_paths) > 1 else "")
    target_stem = Path(target_video_fp).stem
    output_fp = os.path.join(out_dir, f"{head_stem}_{target_stem}_{ts}_swap.mp4")

    cmd = build_roop_cmd(
        head_image_fp=source_paths[0],
        target_fp=target_video_fp,
        output_fp=output_fp,
        use_enhancer=use_enhancer,
        face_sim_dist=face_sim_dist,
        threads=threads,
        skip_nonswap_frame=skip_nonswap_frame,
        use_many_faces=use_many_faces,
        keep_fps=keep_fps,
        source_paths=source_paths,
    )
    code, log_text = run_roop(
        cmd,
        use_enhancer=use_enhancer,
        progress_cb=lambda frac, desc: progress(frac, desc=desc),
    )
    if code != 0 or not os.path.isfile(output_fp):
        raise gr.Error(f"视频处理失败 (exit={code})，请查看日志")
    gr.Info("视频换脸完成！")
    return output_fp, f"完成: {os.path.relpath(output_fp, OUTPUTS_DIR)}\n\n{log_text[-2000:]}", render_topbar_html()


def process_batch_videos(
    head_image_fp,
    extra_head_files,
    target_media_files,
    output_folder,
    auto_archive_input,
    use_enhancer,
    skip_nonswap_frame,
    use_many_faces,
    keep_fps,
    face_sim_dist,
    threads,
    progress=gr.Progress(),
):
    source_paths = collect_source_images(head_image_fp, extra_head_files)
    if not source_paths:
        raise gr.Error("请先在左侧上传或选择一个 AI 人物头像")
    if not target_media_files:
        raise gr.Error("请至少上传一个目标图片或视频")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    head_stem = Path(source_paths[0]).stem + (f"_avg{len(source_paths)}" if len(source_paths) > 1 else "")
    base_out = resolve_output_dir(output_folder)
    batch_dir = os.path.join(base_out, f"batch_{head_stem}_{ts}")
    os.makedirs(batch_dir, exist_ok=True)

    media_paths = [f if isinstance(f, str) else f.name for f in target_media_files]
    total = len(media_paths)
    succeeded_files = []
    logs = [f"开始批量处理：共 {total} 个文件（图/视频自动识别），参考人脸={len(source_paths)}张，目录={os.path.relpath(batch_dir, OUTPUTS_DIR)}"]

    for idx, mpath in enumerate(media_paths, start=1):
        if auto_archive_input:
            archive_uploaded_input(mpath)
        mname = os.path.basename(mpath)
        ext = Path(mpath).suffix.lower()
        target_stem = Path(mpath).stem

        if ext in IMAGE_EXTS:
            kind_label = "图片"
            output_fp = os.path.join(batch_dir, f"{head_stem}_{target_stem}_swap.jpeg")
            cmd = build_roop_cmd(
                head_image_fp=source_paths[0],
                target_fp=mpath,
                output_fp=output_fp,
                use_enhancer=use_enhancer,
                face_sim_dist=face_sim_dist,
                threads=threads,
                skip_nonswap_frame=False,
                use_many_faces=use_many_faces,
                keep_fps=False,
                source_paths=source_paths,
            )
        elif ext in VIDEO_EXTS:
            kind_label = "视频"
            output_fp = os.path.join(batch_dir, f"{head_stem}_{target_stem}_swap.mp4")
            cmd = build_roop_cmd(
                head_image_fp=source_paths[0],
                target_fp=mpath,
                output_fp=output_fp,
                use_enhancer=use_enhancer,
                face_sim_dist=face_sim_dist,
                threads=threads,
                skip_nonswap_frame=skip_nonswap_frame,
                use_many_faces=use_many_faces,
                keep_fps=keep_fps,
                source_paths=source_paths,
            )
        else:
            logs.append(f"[SKIP {idx}/{total}] 不支持的格式: {mname}")
            continue

        def make_cb(i=idx, name=mname, kind=kind_label):
            base = (i - 1) / total
            span = 1.0 / total
            return lambda frac, desc: progress(base + span * frac, desc=f"[{kind} {i}/{total}: {name}] {desc}")

        code, log_text = run_roop(cmd, use_enhancer=use_enhancer, progress_cb=make_cb())
        if code == 0 and os.path.isfile(output_fp):
            succeeded_files.append(output_fp)
            logs.append(f"[OK {idx}/{total}] ({kind_label}) {mname} -> {os.path.basename(output_fp)}")
        else:
            tail = log_text.splitlines()[-5:] if log_text else []
            logs.append(f"[FAIL {idx}/{total}] ({kind_label}) {mname} (exit={code}) {' | '.join(tail)}")

    progress(1.0, desc="打包结果中...")
    zip_path = None
    if succeeded_files:
        zip_path = os.path.join(batch_dir, f"batch_{head_stem}_{ts}.zip")
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as zf:
            for fp in succeeded_files:
                zf.write(fp, arcname=os.path.basename(fp))
        logs.append(f"\n全部完成：成功 {len(succeeded_files)}/{total}，已打包: {os.path.basename(zip_path)}")
        gr.Info(f"批量完成：成功 {len(succeeded_files)}/{total}")
    else:
        logs.append(f"\n处理结束：成功 0/{total}，请检查日志")
        gr.Warning("批量处理全部失败，请查看日志")

    return zip_path, succeeded_files, "\n".join(logs), render_topbar_html()


# ---------------------------------------------------------------------------
# Asset Library Handlers
# ---------------------------------------------------------------------------

def preview_asset(category: str, rel_path: Optional[str]):
    if not rel_path:
        return (
            gr.update(value=None, visible=False),
            gr.update(value=None, visible=False),
            None,
            "请选择左侧列表中的文件进行预览",
        )
    base_dir = CATEGORY_DIRS.get(category, OUTPUTS_DIR)
    full_path = os.path.join(base_dir, rel_path)
    if not is_within_dir(full_path, base_dir) or not os.path.isfile(full_path):
        return (
            gr.update(value=None, visible=False),
            gr.update(value=None, visible=False),
            None,
            f"文件不存在: {rel_path}",
        )

    ext = Path(full_path).suffix.lower()
    size_mb = os.path.getsize(full_path) / (1024 * 1024)
    info = f"**{os.path.basename(rel_path)}** · `{rel_path}` · {size_mb:.2f} MB"
    if ext in VIDEO_EXTS:
        return (
            gr.update(value=full_path, visible=True),
            gr.update(value=None, visible=False),
            full_path,
            info,
        )
    if ext in IMAGE_EXTS:
        return (
            gr.update(value=None, visible=False),
            gr.update(value=full_path, visible=True),
            full_path,
            info,
        )
    return (
        gr.update(value=None, visible=False),
        gr.update(value=None, visible=False),
        full_path,
        info,
    )


def refresh_asset_view(category: str, folder_filter: str = "全部"):
    base_dir = CATEGORY_DIRS.get(category, OUTPUTS_DIR)
    subfolders = list_subfolders(base_dir)
    filter_choices = ["全部"] + subfolders
    if folder_filter not in filter_choices:
        folder_filter = "全部"

    items = scan_assets(base_dir, folder_filter)
    table_rows = [
        [it["name"], it["folder"], it["kind"], f"{it['size_mb']:.2f} MB", it["mtime_str"], it["rel_path"]]
        for it in items
    ]
    rel_choices = [it["rel_path"] for it in items]
    first_rel = rel_choices[0] if rel_choices else None
    total_mb = sum(it["size_mb"] for it in items)
    summary = f"共 **{len(items)}** 个文件 · 合计 **{total_mb:.1f} MB**"

    vid_u, img_u, dl_val, info_md = preview_asset(category, first_rel)
    return (
        gr.update(choices=filter_choices, value=folder_filter),
        gr.update(choices=subfolders, value=subfolders[0] if subfolders else "."),
        table_rows,
        gr.update(choices=rel_choices, value=[]),
        gr.update(choices=rel_choices, value=first_rel),
        summary,
        vid_u,
        img_u,
        dl_val,
        info_md,
        gr.update(choices=list_subfolders(OUTPUTS_DIR)),
        render_topbar_html(),
    )


def on_asset_table_select(category: str, table_data, evt: gr.SelectData):
    if evt is None or evt.index is None:
        return gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
    row_idx = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
    rows = table_data.values.tolist() if hasattr(table_data, "values") else (table_data or [])
    if row_idx < 0 or row_idx >= len(rows):
        return gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
    rel_path = rows[row_idx][5]
    vid_u, img_u, dl_val, info_md = preview_asset(category, rel_path)
    return gr.update(value=rel_path), vid_u, img_u, dl_val, info_md


def create_asset_folder(category: str, new_folder_name: str, current_filter: str):
    base_dir = CATEGORY_DIRS.get(category, OUTPUTS_DIR)
    cleaned = sanitize_name(new_folder_name, fallback="")
    if not cleaned:
        gr.Warning("请输入有效的文件夹名称")
        return (*refresh_asset_view(category, current_filter), "")
    target = os.path.join(base_dir, cleaned)
    if not is_within_dir(target, base_dir):
        gr.Warning("非法文件夹路径")
        return (*refresh_asset_view(category, current_filter), "")
    os.makedirs(target, exist_ok=True)
    gr.Info(f"已新建文件夹：{cleaned}")
    return (*refresh_asset_view(category, cleaned), "")


def move_selected_assets(category: str, selected_rels: List[str], dest_folder: str, current_filter: str):
    base_dir = CATEGORY_DIRS.get(category, OUTPUTS_DIR)
    if not selected_rels:
        gr.Warning("请先勾选要移动的文件")
        return refresh_asset_view(category, current_filter)
    dest_dir = base_dir if dest_folder in ("", ".", None) else os.path.join(base_dir, dest_folder)
    if not is_within_dir(dest_dir, base_dir):
        gr.Warning("目标文件夹路径非法")
        return refresh_asset_view(category, current_filter)
    os.makedirs(dest_dir, exist_ok=True)

    moved = 0
    for rel in selected_rels:
        src = os.path.join(base_dir, rel)
        if not is_within_dir(src, base_dir) or not os.path.isfile(src):
            continue
        dst = os.path.join(dest_dir, os.path.basename(src))
        if os.path.abspath(src) == os.path.abspath(dst):
            continue
        if os.path.exists(dst):
            stem, ext = os.path.splitext(os.path.basename(src))
            dst = os.path.join(dest_dir, f"{stem}_{datetime.now().strftime('%H%M%S')}{ext}")
        shutil.move(src, dst)
        cat_key = "outputs" if base_dir == OUTPUTS_DIR else ("inputs" if base_dir == INPUTS_DIR else "heads")
        ASSET_DB.move_file(src, dst, cat_key, base_dir)
        moved += 1

    gr.Info(f"已移动 {moved} 个文件到 '{dest_folder}'")
    return refresh_asset_view(category, current_filter)


def rename_selected_asset(category: str, selected_rels: List[str], new_name: str, current_filter: str):
    base_dir = CATEGORY_DIRS.get(category, OUTPUTS_DIR)
    if not selected_rels or len(selected_rels) != 1:
        gr.Warning("重命名时请只勾选 1 个文件")
        return (*refresh_asset_view(category, current_filter), "")
    src = os.path.join(base_dir, selected_rels[0])
    if not is_within_dir(src, base_dir) or not os.path.isfile(src):
        gr.Warning("源文件不存在")
        return (*refresh_asset_view(category, current_filter), "")
    cleaned = sanitize_name(new_name, fallback="")
    if not cleaned:
        gr.Warning("请输入新文件名")
        return (*refresh_asset_view(category, current_filter), "")
    orig_ext = Path(src).suffix
    if not Path(cleaned).suffix and orig_ext:
        cleaned += orig_ext
    dst = os.path.join(os.path.dirname(src), cleaned)
    if not is_within_dir(dst, base_dir) or os.path.exists(dst):
        gr.Warning(f"无法重命名（非法或同名文件已存在）：{cleaned}")
        return (*refresh_asset_view(category, current_filter), "")
    os.rename(src, dst)
    cat_key = "outputs" if base_dir == OUTPUTS_DIR else ("inputs" if base_dir == INPUTS_DIR else "heads")
    ASSET_DB.move_file(src, dst, cat_key, base_dir)
    gr.Info(f"已重命名为：{cleaned}")
    return (*refresh_asset_view(category, current_filter), "")


def delete_selected_assets(category: str, selected_rels: List[str], current_filter: str):
    base_dir = CATEGORY_DIRS.get(category, OUTPUTS_DIR)
    if not selected_rels:
        gr.Warning("请先勾选要删除的文件")
        return refresh_asset_view(category, current_filter)
    deleted = 0
    for rel in selected_rels:
        src = os.path.join(base_dir, rel)
        if is_within_dir(src, base_dir) and os.path.isfile(src):
            os.remove(src)
            ASSET_DB.remove_file(src)
            deleted += 1
    gr.Info(f"已删除 {deleted} 个文件")
    return refresh_asset_view(category, current_filter)


def preview_single_input(file_obj):
    if not file_obj:
        return gr.update(value=None, visible=False), gr.update(value=None, visible=False), "支持拖拽或点击上传任意图片（jpg/png/webp）或视频（mp4/mov/mkv）"
    fp = file_obj if isinstance(file_obj, str) else file_obj.name
    if not fp or not os.path.isfile(fp):
        return gr.update(value=None, visible=False), gr.update(value=None, visible=False), "文件无效"
    ext = Path(fp).suffix.lower()
    size_mb = os.path.getsize(fp) / (1024 * 1024)
    if ext in VIDEO_EXTS:
        return (
            gr.update(value=fp, visible=True),
            gr.update(value=None, visible=False),
            f"已识别为 **视频**：`{os.path.basename(fp)}` ({size_mb:.2f} MB) → 将走视频换脸管线",
        )
    if ext in IMAGE_EXTS:
        return (
            gr.update(value=None, visible=False),
            gr.update(value=fp, visible=True),
            f"已识别为 **图片**：`{os.path.basename(fp)}` ({size_mb:.2f} MB) → 将走图片换脸管线",
        )
    return (
        gr.update(value=None, visible=False),
        gr.update(value=None, visible=False),
        f"不支持的文件格式：`{ext}`，请上传常见图片或视频",
    )


def process_single_media(
    head_image_fp,
    extra_head_files,
    target_file_obj,
    output_folder,
    auto_archive_input,
    use_enhancer,
    skip_nonswap_frame,
    use_many_faces,
    keep_fps,
    face_sim_dist,
    threads,
    progress=gr.Progress(),
):
    if not collect_source_images(head_image_fp, extra_head_files):
        raise gr.Error("请先在左侧上传或选择一个 AI 人物头像")
    if not target_file_obj:
        raise gr.Error("请先上传目标图片或视频")

    target_fp = target_file_obj if isinstance(target_file_obj, str) else target_file_obj.name
    if not target_fp or not os.path.isfile(target_fp):
        raise gr.Error("上传文件无效，请重新上传")

    ext = Path(target_fp).suffix.lower()
    if ext in IMAGE_EXTS:
        out_fp, log_txt, topbar = process_image(
            head_image_fp=head_image_fp,
            extra_head_files=extra_head_files,
            target_image_fp=target_fp,
            output_folder=output_folder,
            auto_archive_input=auto_archive_input,
            use_enhancer=use_enhancer,
            use_many_faces=use_many_faces,
            face_sim_dist=face_sim_dist,
            threads=threads,
            progress=progress,
        )
        return (
            gr.update(value=None, visible=False),
            gr.update(value=out_fp, visible=True),
            out_fp,
            log_txt,
            topbar,
        )
    if ext in VIDEO_EXTS:
        out_fp, log_txt, topbar = process_video(
            head_image_fp=head_image_fp,
            extra_head_files=extra_head_files,
            target_video_fp=target_fp,
            output_folder=output_folder,
            auto_archive_input=auto_archive_input,
            use_enhancer=use_enhancer,
            skip_nonswap_frame=skip_nonswap_frame,
            use_many_faces=use_many_faces,
            keep_fps=keep_fps,
            face_sim_dist=face_sim_dist,
            threads=threads,
            progress=progress,
        )
        return (
            gr.update(value=out_fp, visible=True),
            gr.update(value=None, visible=False),
            out_fp,
            log_txt,
            topbar,
        )
    raise gr.Error(f"不支持的文件格式 ({ext})，请上传图片或视频")


def send_asset_to_workspace(category: str, rel_path: Optional[str]):
    if not rel_path:
        gr.Warning("请先选择要载入的文件")
        return gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
    base_dir = CATEGORY_DIRS.get(category, OUTPUTS_DIR)
    full_path = os.path.join(base_dir, rel_path)
    if not is_within_dir(full_path, base_dir) or not os.path.isfile(full_path):
        gr.Warning("文件不存在")
        return gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
    ext = Path(full_path).suffix.lower()
    if category == "AI 人物库 (heads)" and ext in IMAGE_EXTS:
        gr.Info(f"已切换当前 AI 人物头像：{os.path.basename(full_path)}")
        return full_path, gr.update(), gr.update(), gr.update(), gr.update()
    if ext in VIDEO_EXTS or ext in IMAGE_EXTS:
        in_vid, in_img, in_hint = preview_single_input(full_path)
        gr.Info(f"已载入到「单文件换脸」：{os.path.basename(full_path)}")
        return gr.update(), full_path, in_vid, in_img, in_hint
    gr.Warning("该文件类型不支持直接载入")
    return gr.update(), gr.update(), gr.update(), gr.update(), gr.update()


# ---------------------------------------------------------------------------
# UI Layout: Slim Topbar + Fixed Left Sidebar + Right Main Workspace
# ---------------------------------------------------------------------------

def toggle_monitor_card(monitor_open: bool, queue_open: bool):
    new_open = not monitor_open
    new_q_open = False if new_open else queue_open
    return (
        new_open,
        new_q_open,
        gr.update(value=get_monitor_pill_label(new_open)),
        gr.update(value=render_telemetry_card_html(), visible=new_open),
        gr.update(value=BATCH_QUEUE.get_pill_label(new_q_open)),
        gr.update(visible=new_q_open),
    )


def toggle_queue_drawer(queue_open: bool, monitor_open: bool):
    new_open = not queue_open
    new_m_open = False if new_open else monitor_open
    return (
        new_open,
        new_m_open,
        gr.update(value=BATCH_QUEUE.get_pill_label(new_open)),
        gr.update(value=BATCH_QUEUE.render_drawer_html(), visible=new_open),
        gr.update(value=get_monitor_pill_label(new_m_open)),
        gr.update(visible=new_m_open),
    )


def refresh_monitor_tick(tracked_single_id: Optional[str]):
    q_summary, q_rows, done_files = BATCH_QUEUE.snapshot()
    if done_files != BATCH_QUEUE._last_done_files:
        BATCH_QUEUE._last_done_files = list(done_files)
        files_upd = done_files
    else:
        files_upd = gr.update()

    # Track single-file tab job completion without blocking UI
    next_single_id = tracked_single_id
    s_vid_u, s_img_u, s_dl_u, s_log_u = gr.update(), gr.update(), gr.update(), gr.update()
    if tracked_single_id:
        job = BATCH_QUEUE.get_job(tracked_single_id)
        if job:
            if job["status"] == "✅ 已完成" and job["done_ok"] and os.path.isfile(job["output_fp"]):
                out_fp = job["output_fp"]
                if job["kind"] == "视频":
                    s_vid_u = gr.update(value=out_fp, visible=True)
                    s_img_u = gr.update(value=None, visible=False)
                else:
                    s_vid_u = gr.update(value=None, visible=False)
                    s_img_u = gr.update(value=out_fp, visible=True)
                s_dl_u = out_fp
                s_log_u = f"完成 ({tracked_single_id}): {os.path.relpath(out_fp, OUTPUTS_DIR)}\n\n{job.get('log_tail', '')}"
                next_single_id = None
            elif job["status"] in ("❌ 失败", "🚫 已取消"):
                s_log_u = f"{job['status']} ({tracked_single_id}): {job['progress']}\n\n{job.get('log_tail', '')}"
                next_single_id = None
            elif job["status"] == "🚀 处理中":
                s_log_u = f"🚀 {tracked_single_id} 处理中 ({job['pct']:.0f}%) · {job['progress']} · 已耗时 {job['elapsed']}"

    return (
        gr.update(value=get_monitor_pill_label(False)),
        render_telemetry_card_html(),
        gr.update(value=BATCH_QUEUE.get_pill_label(False)),
        BATCH_QUEUE.render_drawer_html(),
        q_summary,
        q_rows,
        files_upd,
        next_single_id,
        s_vid_u,
        s_img_u,
        s_dl_u,
        s_log_u,
    )


def build_demo():
    start_metrics_sampler()
    threading.Thread(
        target=lambda: print(
            "[ASSET_DB] Sync complete:",
            ASSET_DB.sync_directories(
                {"heads": HEADS_DIR, "inputs": INPUTS_DIR, "outputs": OUTPUTS_DIR},
                ASSET_EXTS,
            ),
            flush=True,
        ),
        daemon=True,
    ).start()
    init_heads = list_head_choices()
    default_head_val = init_heads[0][1] if init_heads else None

    with gr.Blocks(title="Roop AIGC Studio") as demo:
        tracked_single_job_state = gr.State(None)

        with gr.Row(elem_classes=["topbar-shell"]):
            topbar_html = gr.HTML(render_topbar_html(), scale=5)
            btn_queue_pill = gr.Button(
                BATCH_QUEUE.get_pill_label(False),
                scale=0,
                min_width=148,
                elem_id="btn_queue_pill",
                elem_classes=["queue-pill-btn"],
            )
            btn_monitor_pill = gr.Button(
                get_monitor_pill_label(False),
                scale=0,
                min_width=190,
                elem_id="btn_monitor_pill",
                elem_classes=["monitor-pill-btn"],
            )

        queue_drawer_html = gr.HTML(
            BATCH_QUEUE.render_drawer_html(),
            elem_id="queue_popover_wrap",
            elem_classes=["floating-popover-wrap"],
        )
        telemetry_card = gr.HTML(
            render_telemetry_card_html(),
            elem_id="telemetry_popover_wrap",
            elem_classes=["floating-popover-wrap", "telemetry-popover"],
        )
        queue_action_bridge = gr.Textbox(elem_id="queue_action_bridge", elem_classes=["hidden-bridge"], show_label=False)
        queue_action_trigger = gr.Button("run", elem_id="queue_action_trigger", elem_classes=["hidden-bridge"])
        hash_check_req = gr.Textbox(elem_id="hash_check_req", elem_classes=["hidden-bridge"], show_label=False)
        hash_check_res = gr.Textbox(elem_id="hash_check_res", elem_classes=["hidden-bridge"], show_label=False)
        hash_check_btn = gr.Button("chk", elem_id="hash_check_btn", elem_classes=["hidden-bridge"])
        instant_commit_req = gr.Textbox(elem_id="instant_commit_req", elem_classes=["hidden-bridge"], show_label=False)
        instant_commit_btn = gr.Button("cmt", elem_id="instant_commit_btn", elem_classes=["hidden-bridge"])
        metrics_timer = gr.Timer(value=4.0)

        with gr.Row(elem_classes=["workbench-row"]):
            # ── 左侧固定配置边栏 (300px) ─────────────────────────────────
            with gr.Column(elem_classes=["sidebar-col"]):
                gr.Markdown("AI 人物头像", elem_classes=["card-title"])
                head_image_fp = gr.Image(
                    value=default_head_val,
                    show_label=False,
                    type="filepath",
                    height=185,
                )

                gr.Markdown("人物库切换 (heads/)", elem_classes=["field-label"])
                with gr.Row(elem_classes=["align-center"]):
                    dropdown = gr.Dropdown(
                        choices=init_heads,
                        value=default_head_val,
                        show_label=False,
                        container=False,
                        interactive=True,
                        scale=4,
                    )
                    btn_refresh_head = gr.Button("🔄", variant="secondary", scale=1, min_width=40)

                with gr.Accordion("🧬 多图平均脸融合 (Norm Embedding)", open=False):
                    extra_head_files = gr.File(
                        show_label=False,
                        file_count="multiple",
                        file_types=["image"],
                    )
                    multi_head_status = gr.Markdown(render_multi_head_status(default_head_val, None))

                with gr.Accordion("💾 保存当前头像到人物库", open=False):
                    character_name = gr.Textbox(
                        show_label=False,
                        container=False,
                        placeholder="输入人物名（如 hero_v1）",
                    )
                    btn_save_head = gr.Button("保存到 heads/", variant="secondary", size="sm")

                gr.HTML('<div class="sidebar-divider"></div>')

                gr.Markdown("输出归档文件夹", elem_classes=["field-label"])
                output_folder_dropdown = gr.Dropdown(
                    choices=list_subfolders(OUTPUTS_DIR),
                    value=".",
                    allow_custom_value=True,
                    show_label=False,
                    container=False,
                )

                gr.Markdown("换脸开关", elem_classes=["field-label"])
                enhancer_checkbox = gr.Checkbox(value=False, label="GFPGAN 面部增强（特写推荐）", container=False)
                use_many_faces = gr.Checkbox(value=True, label="大动作/多人模式 (many-faces)", container=False)
                keep_fps_checkbox = gr.Checkbox(value=True, label="保持原视频帧率 (keep-fps)", container=False)

                with gr.Accordion("⚙️ 高级参数", open=False):
                    skip_nonswap_checkbox = gr.Checkbox(value=False, label="剔除未替换帧 (skip_nonswap_frame)", container=False)
                    auto_archive_checkbox = gr.Checkbox(value=True, label="上传素材自动归档 inputs/", container=False)
                    face_sim_dist = gr.Number(value=DEFAULT_FACE_SIM_DIST, label="FACE_SIM_DIST", container=False)
                    threads_slider = gr.Slider(
                        minimum=1,
                        maximum=24,
                        step=1,
                        value=DEFAULT_THREADS,
                        label="执行线程数（Colab T4 推荐 4）",
                    )

            # ── 右侧主工作区 (Tabs 顶格展示，首屏零滚动) ───────────────────
            with gr.Column(elem_classes=["workspace-col"]):
                with gr.Tabs():
                    # Tab 1: 统一单文件换脸（自动识别图片或视频并路由）
                    with gr.Tab("🎬 单文件换脸（图 / 视频）"):
                        with gr.Row(equal_height=True):
                            with gr.Column(scale=1, elem_classes=["panel-card"]):
                                gr.Markdown("上传目标图片或动作视频", elem_classes=["card-title"])
                                gr.HTML(
                                    """
                                    <div class="instant-dropzone" data-mode="single">
                                      <div class="dz-title">⚡ 秒传拖拽区：点击或拖入图片 / 视频</div>
                                      <div class="dz-sub">本地先验指纹 (SQLite MD5/SHA256) · 已有文件 0 秒复用不重复上传</div>
                                      <div class="dz-status"></div>
                                    </div>
                                    """
                                )
                                single_target_file = gr.File(
                                    show_label=False,
                                    file_count="single",
                                    file_types=["image", "video"],
                                )
                                single_input_hint = gr.Markdown("支持拖拽或点击上传任意图片（jpg/png/webp）或视频（mp4/mov/mkv）")
                                single_input_video = gr.Video(show_label=False, height=280, visible=False)
                                single_input_image = gr.Image(show_label=False, type="filepath", height=280, visible=False)
                                btn_single_run = gr.Button("🚀 开始换脸（自动识别图/视频）", variant="primary", size="lg")

                            with gr.Column(scale=1, elem_classes=["panel-card"]):
                                gr.Markdown("换脸结果", elem_classes=["card-title"])
                                single_output_video = gr.Video(show_label=False, height=310, visible=False)
                                single_output_image = gr.Image(show_label=False, type="filepath", height=310, visible=False)
                                single_output_download = gr.File(label="下载结果文件")
                                with gr.Accordion("📋 运行日志", open=False):
                                    single_log = gr.Textbox(show_label=False, container=False, lines=7, interactive=False)

                    # Tab 2: 异步批量队列（边跑边追加多图 / 多视频）
                    with gr.Tab("📦 批量队列（图 / 视频）"):
                        with gr.Row(equal_height=False):
                            with gr.Column(scale=1, elem_classes=["panel-card"]):
                                gr.Markdown("上传目标图片或视频（支持运行中持续追加到队尾）", elem_classes=["card-title"])
                                gr.HTML(
                                    """
                                    <div class="instant-dropzone" data-mode="batch">
                                      <div class="dz-title">⚡ 秒传批量追加区：拖入多张图 / 多个视频直接入队</div>
                                      <div class="dz-sub">已有文件 0 秒跳过上传直接进队列 · 新文件自动上传并写入 SQLite 索引</div>
                                      <div class="dz-status"></div>
                                    </div>
                                    """
                                )
                                batch_videos_input = gr.File(
                                    show_label=False,
                                    file_count="multiple",
                                    file_types=["image", "video"],
                                )
                                btn_batch = gr.Button("➕ 加入处理队列（秒级入队，不阻塞继续上传）", variant="primary", size="lg")
                                with gr.Row(elem_classes=["align-center"]):
                                    btn_queue_cancel = gr.Button("⏹️ 取消排队项", variant="secondary", size="sm")
                                    btn_queue_clear = gr.Button("🧹 清理已结束记录", variant="secondary", size="sm")

                            with gr.Column(scale=1, elem_classes=["panel-card"]):
                                gr.Markdown("已完成产物下载（自动归档 outputs/）", elem_classes=["card-title"])
                                batch_files_output = gr.Files(label="队列已完成文件")
                                with gr.Row(elem_classes=["align-center"]):
                                    btn_queue_zip = gr.Button("📦 打包全部已完成 (.zip)", variant="secondary", size="sm")
                                batch_zip_output = gr.File(label="一键打包下载 (.zip)")

                        with gr.Column(elem_classes=["panel-card"]):
                            queue_summary_md = gr.Markdown("队列总览：🚀 处理中 **0** · ⏳ 排队中 **0** · ✅ 已完成 **0** · ❌ 失败 **0**（每 3 秒自动刷新，支持随时追加新文件）")
                            queue_table = gr.Dataframe(
                                headers=["ID", "文件名", "类型", "人物", "状态", "进度 / 详情", "耗时"],
                                datatype=["str", "str", "str", "str", "str", "str", "str"],
                                interactive=False,
                            )

                    # Tab 3: 资产库
                    with gr.Tab("🗂️ 资产库"):
                        with gr.Column(elem_classes=["panel-card"]):
                            with gr.Row(elem_classes=["align-end"]):
                                asset_category = gr.Radio(
                                    choices=list(CATEGORY_DIRS.keys()),
                                    value="生成产物 (outputs)",
                                    label="资产分类",
                                    container=False,
                                    scale=3,
                                )
                                asset_folder_filter = gr.Dropdown(
                                    choices=["全部"] + list_subfolders(OUTPUTS_DIR),
                                    value="全部",
                                    label="筛选文件夹",
                                    container=False,
                                    scale=2,
                                )
                                new_folder_input = gr.Textbox(
                                    label="新建文件夹",
                                    placeholder="如: 武打CG",
                                    container=False,
                                    scale=2,
                                )
                                btn_create_folder = gr.Button("➕ 新建", variant="secondary", scale=1, min_width=76)
                                btn_asset_refresh = gr.Button("🔄 刷新", variant="secondary", scale=1, min_width=76)
                            asset_summary = gr.Markdown("正在加载资产列表...")

                        with gr.Row(equal_height=False):
                            with gr.Column(scale=3, elem_classes=["panel-card"]):
                                asset_table = gr.Dataframe(
                                    headers=["文件名", "文件夹", "类型", "大小", "修改时间", "相对路径"],
                                    datatype=["str", "str", "str", "str", "str", "str"],
                                    interactive=False,
                                    label="点击任意行在右侧预览",
                                )
                                asset_multiselect = gr.CheckboxGroup(
                                    choices=[],
                                    label="勾选批量操作的文件",
                                    elem_classes=["asset-checkboxes"],
                                )
                                with gr.Row(elem_classes=["align-end"]):
                                    move_dest_folder = gr.Dropdown(
                                        choices=list_subfolders(OUTPUTS_DIR),
                                        value=".",
                                        label="归档目标文件夹",
                                        container=False,
                                        scale=2,
                                    )
                                    btn_move_assets = gr.Button("📁 移动选中", variant="secondary", scale=1)
                                    btn_delete_assets = gr.Button("🗑️ 删除选中", variant="stop", scale=1)
                                with gr.Row(elem_classes=["align-end"]):
                                    rename_input = gr.Textbox(
                                        label="重命名（单选）",
                                        placeholder="输入新文件名",
                                        container=False,
                                        scale=3,
                                    )
                                    btn_rename_asset = gr.Button("✏️ 重命名", variant="secondary", scale=1)

                            with gr.Column(scale=2, elem_classes=["panel-card"]):
                                gr.Markdown("预览与复用", elem_classes=["card-title"])
                                preview_selector = gr.Dropdown(choices=[], show_label=False, container=False, interactive=True)
                                preview_info = gr.Markdown("请选择文件预览")
                                preview_video = gr.Video(show_label=False, height=260, visible=False)
                                preview_image = gr.Image(show_label=False, type="filepath", height=260, visible=False)
                                preview_download = gr.File(label="下载原文件")
                                btn_send_to_work = gr.Button("⚡ 载入到工作区", variant="primary")

        # -------------------------------------------------------------------
        # Event Bindings
        # -------------------------------------------------------------------
        queue_action_trigger.click(
            handle_queue_bridge_action,
            inputs=[queue_action_bridge],
            outputs=[btn_queue_pill, queue_drawer_html, queue_summary_md, queue_table, batch_files_output],
        )
        hash_check_btn.click(
            handle_hash_check_bridge,
            inputs=[hash_check_req],
            outputs=[hash_check_res],
        )
        instant_commit_btn.click(
            handle_instant_commit,
            inputs=[
                instant_commit_req,
                head_image_fp,
                extra_head_files,
                output_folder_dropdown,
                auto_archive_checkbox,
                enhancer_checkbox,
                skip_nonswap_checkbox,
                use_many_faces,
                keep_fps_checkbox,
                face_sim_dist,
                threads_slider,
            ],
            outputs=[
                single_target_file,
                single_input_video,
                single_input_image,
                single_input_hint,
                queue_summary_md,
                queue_table,
                batch_files_output,
                topbar_html,
                btn_queue_pill,
                queue_drawer_html,
            ],
        )
        metrics_timer.tick(
            refresh_monitor_tick,
            inputs=[tracked_single_job_state],
            outputs=[
                btn_monitor_pill,
                telemetry_card,
                btn_queue_pill,
                queue_drawer_html,
                queue_summary_md,
                queue_table,
                batch_files_output,
                tracked_single_job_state,
                single_output_video,
                single_output_image,
                single_output_download,
                single_log,
            ],
        )

        head_image_fp.change(
            render_multi_head_status,
            inputs=[head_image_fp, extra_head_files],
            outputs=[multi_head_status],
        )
        extra_head_files.change(
            render_multi_head_status,
            inputs=[head_image_fp, extra_head_files],
            outputs=[multi_head_status],
        )
        dropdown.change(on_dropdown_select, inputs=[dropdown], outputs=[dropdown, head_image_fp])
        btn_save_head.click(
            save_head_to_library,
            inputs=[head_image_fp, character_name],
            outputs=[dropdown, character_name, topbar_html],
        )
        btn_refresh_head.click(
            refresh_heads,
            outputs=[dropdown, output_folder_dropdown, topbar_html],
        )

        single_target_file.change(
            preview_single_input,
            inputs=[single_target_file],
            outputs=[single_input_video, single_input_image, single_input_hint],
        )
        btn_single_run.click(
            enqueue_single_media,
            inputs=[
                head_image_fp,
                extra_head_files,
                single_target_file,
                output_folder_dropdown,
                auto_archive_checkbox,
                enhancer_checkbox,
                skip_nonswap_checkbox,
                use_many_faces,
                keep_fps_checkbox,
                face_sim_dist,
                threads_slider,
            ],
            outputs=[
                tracked_single_job_state,
                single_log,
                topbar_html,
                btn_queue_pill,
                queue_drawer_html,
                queue_summary_md,
                queue_table,
            ],
        )
        btn_batch.click(
            enqueue_batch_media,
            inputs=[
                head_image_fp,
                extra_head_files,
                batch_videos_input,
                output_folder_dropdown,
                auto_archive_checkbox,
                enhancer_checkbox,
                skip_nonswap_checkbox,
                use_many_faces,
                keep_fps_checkbox,
                face_sim_dist,
                threads_slider,
            ],
            outputs=[
                batch_videos_input,
                queue_summary_md,
                queue_table,
                batch_files_output,
                topbar_html,
                btn_queue_pill,
                queue_drawer_html,
            ],
        )
        btn_queue_cancel.click(
            cancel_queue_pending,
            outputs=[queue_summary_md, queue_table, batch_files_output],
        )
        btn_queue_clear.click(
            clear_queue_finished,
            outputs=[queue_summary_md, queue_table, batch_files_output],
        )
        btn_queue_zip.click(
            zip_queue_completed,
            outputs=[batch_zip_output],
        )

        # Asset Library Bindings
        asset_refresh_outputs = [
            asset_folder_filter,
            move_dest_folder,
            asset_table,
            asset_multiselect,
            preview_selector,
            asset_summary,
            preview_video,
            preview_image,
            preview_download,
            preview_info,
            output_folder_dropdown,
            topbar_html,
        ]

        asset_category.change(
            lambda cat: refresh_asset_view(cat, "全部"),
            inputs=[asset_category],
            outputs=asset_refresh_outputs,
        )
        asset_folder_filter.change(
            refresh_asset_view,
            inputs=[asset_category, asset_folder_filter],
            outputs=asset_refresh_outputs,
        )
        btn_asset_refresh.click(
            refresh_asset_view,
            inputs=[asset_category, asset_folder_filter],
            outputs=asset_refresh_outputs,
        )
        btn_create_folder.click(
            create_asset_folder,
            inputs=[asset_category, new_folder_input, asset_folder_filter],
            outputs=[*asset_refresh_outputs, new_folder_input],
        )
        btn_move_assets.click(
            move_selected_assets,
            inputs=[asset_category, asset_multiselect, move_dest_folder, asset_folder_filter],
            outputs=asset_refresh_outputs,
        )
        btn_rename_asset.click(
            rename_selected_asset,
            inputs=[asset_category, asset_multiselect, rename_input, asset_folder_filter],
            outputs=[*asset_refresh_outputs, rename_input],
        )
        btn_delete_assets.click(
            delete_selected_assets,
            inputs=[asset_category, asset_multiselect, asset_folder_filter],
            outputs=asset_refresh_outputs,
        )
        preview_selector.change(
            preview_asset,
            inputs=[asset_category, preview_selector],
            outputs=[preview_video, preview_image, preview_download, preview_info],
        )
        asset_table.select(
            on_asset_table_select,
            inputs=[asset_category, asset_table],
            outputs=[preview_selector, preview_video, preview_image, preview_download, preview_info],
        )
        btn_send_to_work.click(
            send_asset_to_workspace,
            inputs=[asset_category, preview_selector],
            outputs=[head_image_fp, single_target_file, single_input_video, single_input_image, single_input_hint],
        )

        demo.load(
            lambda: refresh_asset_view("生成产物 (outputs)", "全部"),
            outputs=asset_refresh_outputs,
        )

    return demo


def parse_args():
    parser = argparse.ArgumentParser(description="Launch Roop AIGC Studio Web UI")
    parser.add_argument("--port", type=int, default=6006, help="Server port (default: 6006)")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link (for Colab)")
    parser.add_argument("--provider", type=str, default=None, help="Execution provider: cuda or cpu")
    parser.add_argument("--threads", type=int, default=None, help="Default execution threads")
    parser.add_argument("--auth", type=str, default=None, help="Optional login in 'user:password' format")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.provider:
        EXECUTION_PROVIDER = args.provider
    if args.threads:
        DEFAULT_THREADS = args.threads

    auth = None
    if args.auth and ":" in args.auth:
        user, pwd = args.auth.split(":", 1)
        auth = (user, pwd)

    theme = gr.themes.Default(
        primary_hue="indigo",
        secondary_hue="slate",
        neutral_hue="slate",
        radius_size="lg",
        spacing_size="sm",
    ).set(
        block_title_background_fill="transparent",
        block_title_border_width="0px",
        block_label_background_fill="transparent",
        block_label_border_width="0px",
        checkbox_label_background_fill="transparent",
        checkbox_label_border_width="0px",
        checkbox_label_shadow="none",
    )

    demo = build_demo()
    demo.queue(default_concurrency_limit=8)
    demo.launch(
        server_name="0.0.0.0",
        server_port=args.port,
        share=args.share,
        auth=auth,
        allowed_paths=[HEADS_DIR, INPUTS_DIR, OUTPUTS_DIR],
        theme=theme,
        css=CUSTOM_CSS,
        head=QUEUE_JS_HEAD,
    )
