import argparse
from collections import deque
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import gradio as gr
import onnxruntime
import psutil

HEADS_DIR = os.path.abspath("heads")
INPUTS_DIR = os.path.abspath("inputs")
OUTPUTS_DIR = os.path.abspath("outputs")

for _d in (HEADS_DIR, INPUTS_DIR, OUTPUTS_DIR):
    os.makedirs(_d, exist_ok=True)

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
    target_dir = INPUTS_DIR if subfolder in ("", ".", None) else os.path.join(INPUTS_DIR, sanitize_name(subfolder))
    os.makedirs(target_dir, exist_ok=True)
    fname = os.path.basename(src_path)
    dst = os.path.join(target_dir, fname)
    try:
        src_size = os.path.getsize(src_path)
        if os.path.isfile(dst) and os.path.getsize(dst) == src_size:
            return dst
        if os.path.isfile(dst):
            stem = Path(fname).stem
            ext = Path(fname).suffix
            ts = datetime.now().strftime("%H%M%S")
            dst = os.path.join(target_dir, f"{stem}_{ts}{ext}")
        shutil.copy2(src_path, dst)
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


def run_roop(cmd, use_enhancer: bool = False, progress_cb=None) -> Tuple[int, str]:
    print("executing cmd:", " ".join(cmd), flush=True)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=env,
    )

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
    def __init__(self):
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._jobs: List[Dict] = []
        self._seq = 0
        self._worker_started = False
        self._last_done_files: List[str] = []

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
    ) -> Tuple[int, int]:
        self.ensure_worker()
        out_dir = resolve_output_dir(output_folder)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        head_base = Path(source_paths[0]).stem
        head_stem = head_base + (f"_avg{len(source_paths)}" if len(source_paths) > 1 else "")
        head_label = f"{head_base} (平均{len(source_paths)}张)" if len(source_paths) > 1 else head_base

        added = 0
        skipped = 0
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
                    "head_label": head_label,
                    "status": "⏳ 排队中",
                    "progress": "等待执行",
                    "elapsed": "-",
                    "output_fp": output_fp,
                    "stage_dir": job_stage_dir,
                    "cmd": cmd,
                    "use_enhancer": use_enhancer,
                    "cancelled": False,
                    "done_ok": False,
                })
                added += 1

        if added > 0:
            self._event.set()
        return added, skipped

    def _next_pending_job(self) -> Optional[Dict]:
        with self._lock:
            for job in self._jobs:
                if job["status"] == "⏳ 排队中" and not job["cancelled"]:
                    job["status"] = "🚀 处理中"
                    job["progress"] = "准备启动..."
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
                    j["progress"] = f"{frac * 100:.0f}% · {desc}"
                    j["elapsed"] = f"{time.monotonic() - start_t:.0f}s"

            try:
                code, log_text = run_roop(job["cmd"], use_enhancer=job["use_enhancer"], progress_cb=_cb)
                elapsed_s = f"{time.monotonic() - t0:.1f}s"
                with self._lock:
                    job["elapsed"] = elapsed_s
                    if code == 0 and os.path.isfile(job["output_fp"]):
                        job["status"] = "✅ 已完成"
                        job["progress"] = os.path.relpath(job["output_fp"], OUTPUTS_DIR)
                        job["done_ok"] = True
                    else:
                        tail = (log_text.splitlines()[-1] if log_text else f"exit={code}")[:90]
                        job["status"] = "❌ 失败"
                        job["progress"] = tail
            except Exception as exc:
                with self._lock:
                    job["elapsed"] = f"{time.monotonic() - t0:.1f}s"
                    job["status"] = "❌ 失败"
                    job["progress"] = str(exc)[:90]
            finally:
                try:
                    shutil.rmtree(job["stage_dir"], ignore_errors=True)
                except Exception:
                    pass

    def cancel_pending(self) -> int:
        cnt = 0
        with self._lock:
            for job in self._jobs:
                if job["status"] == "⏳ 排队中":
                    job["cancelled"] = True
                    job["status"] = "🚫 已取消"
                    job["progress"] = "用户取消"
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

    def pack_completed_zip(self) -> Optional[str]:
        with self._lock:
            files = [j["output_fp"] for j in self._jobs if j["done_ok"] and os.path.isfile(j["output_fp"])]
        if not files:
            return None
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        zip_path = os.path.join(OUTPUTS_DIR, f"queue_batch_{ts}.zip")
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as zf:
            for fp in files:
                zf.write(fp, arcname=os.path.basename(fp))
        return zip_path

    def snapshot(self) -> Tuple[str, List[List[str]], List[str]]:
        with self._lock:
            n_run = sum(1 for j in self._jobs if j["status"] == "🚀 处理中")
            n_wait = sum(1 for j in self._jobs if j["status"] == "⏳ 排队中")
            n_ok = sum(1 for j in self._jobs if j["status"] == "✅ 已完成")
            n_fail = sum(1 for j in self._jobs if j["status"] == "❌ 失败")
            summary = (
                f"队列总览：🚀 处理中 **{n_run}** · ⏳ 排队中 **{n_wait}** · "
                f"✅ 已完成 **{n_ok}** · ❌ 失败 **{n_fail}**（每 3 秒自动刷新，支持随时追加新文件）"
            )
            rows = [
                [j["id"], j["filename"], j["kind"], j["head_label"], j["status"], j["progress"], j["elapsed"]]
                for j in reversed(self._jobs)
            ]
            done_files = [j["output_fp"] for j in self._jobs if j["done_ok"] and os.path.isfile(j["output_fp"])]
        return summary, rows, done_files


BATCH_QUEUE = BatchQueueManager()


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
    added, skipped = BATCH_QUEUE.enqueue(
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
    )
    if added > 0:
        msg = f"已追加 {added} 个任务到队尾" + (f"（跳过 {skipped} 个不支持格式）" if skipped else "")
        gr.Info(msg)
    else:
        gr.Warning("没有有效文件加入队列（请上传图片或视频）")

    summary, rows, done_files = BATCH_QUEUE.snapshot()
    BATCH_QUEUE._last_done_files = list(done_files)
    return None, summary, rows, done_files, render_topbar_html()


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

def toggle_monitor_card(is_open: bool):
    new_open = not is_open
    return (
        new_open,
        gr.update(value=get_monitor_pill_label(new_open)),
        gr.update(value=render_telemetry_card_html(), visible=new_open),
    )


def refresh_monitor_tick(is_open: bool):
    q_summary, q_rows, done_files = BATCH_QUEUE.snapshot()
    if done_files != BATCH_QUEUE._last_done_files:
        BATCH_QUEUE._last_done_files = list(done_files)
        files_upd = done_files
    else:
        files_upd = gr.update()

    if is_open:
        return (
            gr.update(value=get_monitor_pill_label(True)),
            gr.update(value=render_telemetry_card_html(), visible=True),
            q_summary,
            q_rows,
            files_upd,
        )
    return (
        gr.update(value=get_monitor_pill_label(False)),
        gr.update(),
        q_summary,
        q_rows,
        files_upd,
    )


def build_demo():
    start_metrics_sampler()
    init_heads = list_head_choices()
    default_head_val = init_heads[0][1] if init_heads else None

    with gr.Blocks(title="Roop AIGC Studio") as demo:
        monitor_open_state = gr.State(False)

        with gr.Row(elem_classes=["topbar-shell"]):
            topbar_html = gr.HTML(render_topbar_html(), scale=5)
            btn_monitor_pill = gr.Button(
                get_monitor_pill_label(False),
                scale=0,
                min_width=195,
                elem_classes=["monitor-pill-btn"],
            )

        telemetry_card = gr.HTML(render_telemetry_card_html(), visible=False)
        metrics_timer = gr.Timer(value=3.0)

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
        btn_monitor_pill.click(
            toggle_monitor_card,
            inputs=[monitor_open_state],
            outputs=[monitor_open_state, btn_monitor_pill, telemetry_card],
        )
        metrics_timer.tick(
            refresh_monitor_tick,
            inputs=[monitor_open_state],
            outputs=[btn_monitor_pill, telemetry_card, queue_summary_md, queue_table, batch_files_output],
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
            process_single_media,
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
            outputs=[single_output_video, single_output_image, single_output_download, single_log, topbar_html],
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
            outputs=[batch_videos_input, queue_summary_md, queue_table, batch_files_output, topbar_html],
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
    demo.queue()
    demo.launch(
        server_name="0.0.0.0",
        server_port=args.port,
        share=args.share,
        auth=auth,
        allowed_paths=[HEADS_DIR, INPUTS_DIR, OUTPUTS_DIR],
        theme=theme,
        css=CUSTOM_CSS,
    )
