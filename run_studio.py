#!/usr/bin/env python3
"""Roop Studio — Lightweight Zero-Framework Web Server & REST API."""

import argparse
import base64
from collections import deque
from datetime import datetime, timedelta, timezone
import hashlib
import http.client
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import mimetypes
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Dict, List, Optional, Tuple
import urllib.error
import urllib.parse
import urllib.request
import zipfile

try:
    import psutil
except ImportError:
    psutil = None

try:
    import onnxruntime
except ImportError:
    onnxruntime = None

try:
    from PIL import Image, ImageOps
except ImportError:
    Image = None
    ImageOps = None

from roop.asset_db import AssetHashDB, compute_file_hashes

# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(SCRIPT_DIR, "studio_web")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
ARCHIVE_EXTS = {".zip"}
ASSET_EXTS = IMAGE_EXTS | VIDEO_EXTS | ARCHIVE_EXTS

DEFAULT_FACE_SIM_DIST = 0.95
TQDM_RE = re.compile(r"(\d+)/(\d+)\s+\[([^,\]]+)(?:,\s*([^,\]]+))?")

mimetypes.add_type("video/mp4", ".mp4")
mimetypes.add_type("video/webm", ".webm")
mimetypes.add_type("video/quicktime", ".mov")
mimetypes.add_type("image/webp", ".webp")
mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("text/css", ".css")


def detect_default_provider() -> str:
    if onnxruntime is None:
        return "cpu"
    try:
        providers = [p.replace("ExecutionProvider", "").lower() for p in onnxruntime.get_available_providers()]
        if "cuda" in providers:
            return "cuda"
    except Exception:
        pass
    return "cpu"


def detect_default_encoder(provider: str) -> str:
    if provider != "cuda":
        return "libx264"
    try:
        # Actually test-encode 1 dummy frame: A100/H100 lack hardware NVENC even when ffmpeg lists it.
        res = subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel", "error",
                "-f", "lavfi",
                "-i", "color=black:s=64x64:d=0.04",
                "-frames:v", "1",
                "-c:v", "h264_nvenc",
                "-f", "null",
                "-",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        if res.returncode == 0:
            return "h264_nvenc"
    except Exception:
        pass
    return "libx264"


def _free_comfyui_vram() -> None:
    """Best-effort ask local ComfyUI (:8188) to unload models before spawning a CUDA face-swap job."""
    try:
        payload = json.dumps({"unload_models": True, "free_memory": True}).encode("utf-8")
        req = urllib.request.Request(
            "http://127.0.0.1:8188/free",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=2.0):
            pass
    except Exception:
        pass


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


def classify_ext(ext: str) -> str:
    ext = ext.lower()
    if ext in VIDEO_EXTS:
        return "video"
    if ext in IMAGE_EXTS:
        return "image"
    if ext in ARCHIVE_EXTS:
        return "archive"
    return "other"


def format_mtime(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M")


def companion_emb_path(img_path: str) -> str:
    root, _ = os.path.splitext(img_path)
    return root + ".emb.json"


def read_norm_meta(img_path: str) -> Optional[Dict]:
    ep = companion_emb_path(img_path)
    if not os.path.isfile(ep):
        return None
    try:
        with open(ep, "r", encoding="utf-8") as fp:
            data = json.load(fp)
        if isinstance(data.get("embedding"), list):
            return {
                "is_norm": True,
                "norm_count": int(data.get("count") or len(data.get("sources") or []) or 1),
                "avg_similarity": data.get("avg_similarity"),
                "norm_sources": data.get("sources") or [],
            }
    except Exception:
        pass
    return None


def build_collage_cover(image_paths: List[str], dst_path: str, size: int = 600) -> None:
    """Create a clean square collage cover image for a multi-image averaged face asset."""
    valid = [p for p in image_paths if os.path.isfile(p)]
    if not valid:
        raise ValueError("没有可用的图片生成封面")
    if Image is None or ImageOps is None:
        shutil.copy2(valid[0], dst_path)
        return

    imgs = []
    try:
        for p in valid[:4]:
            im = Image.open(p)
            im = ImageOps.exif_transpose(im)
            if im.mode != "RGB":
                im = im.convert("RGB")
            imgs.append(im)

        canvas = Image.new("RGB", (size, size), (15, 23, 42))
        gap = 4
        n = len(imgs)
        if n == 1:
            canvas.paste(ImageOps.fit(imgs[0], (size, size), Image.Resampling.LANCZOS), (0, 0))
        elif n == 2:
            w = (size - gap) // 2
            canvas.paste(ImageOps.fit(imgs[0], (w, size), Image.Resampling.LANCZOS), (0, 0))
            canvas.paste(ImageOps.fit(imgs[1], (size - w - gap, size), Image.Resampling.LANCZOS), (w + gap, 0))
        elif n == 3:
            w_left = int(size * 0.56)
            w_right = size - w_left - gap
            h_half = (size - gap) // 2
            canvas.paste(ImageOps.fit(imgs[0], (w_left, size), Image.Resampling.LANCZOS), (0, 0))
            canvas.paste(ImageOps.fit(imgs[1], (w_right, h_half), Image.Resampling.LANCZOS), (w_left + gap, 0))
            canvas.paste(ImageOps.fit(imgs[2], (w_right, size - h_half - gap), Image.Resampling.LANCZOS), (w_left + gap, h_half + gap))
        else:
            half = (size - gap) // 2
            coords = [(0, 0), (half + gap, 0), (0, half + gap), (half + gap, half + gap)]
            for im, (x, y) in zip(imgs[:4], coords):
                canvas.paste(ImageOps.fit(im, (half, half), Image.Resampling.LANCZOS), (x, y))

        canvas.save(dst_path, format="JPEG", quality=92, optimize=True)
    finally:
        for im in imgs:
            try:
                im.close()
            except Exception:
                pass


def build_file_url(category: str, rel_path: str, download: bool = False, thumb: bool = False) -> str:
    encoded = urllib.parse.quote(rel_path.replace("\\", "/"), safe="/")
    params = []
    if download:
        params.append("download=1")
    if thumb:
        params.append("thumb=1")
    qs = ("?" + "&".join(params)) if params else ""
    return f"/api/files/{category}/{encoded}{qs}"


# ---------------------------------------------------------------------------
# Background Hardware Telemetry Sampler (30-min rolling window)
# ---------------------------------------------------------------------------

class TelemetrySampler:
    def __init__(self, max_samples: int = 600, interval_sec: float = 3.0):
        self._lock = threading.Lock()
        self._history: deque = deque(maxlen=max_samples)
        self._interval = interval_sec
        self._started = False
        self._has_nvidia = shutil.which("nvidia-smi") is not None

    def sample_once(self) -> Dict:
        cpu_pct = 0.0
        if psutil is not None:
            try:
                cpu_pct = float(psutil.cpu_percent(interval=None))
            except Exception:
                cpu_pct = 0.0

        gpu_pct = None
        vram_used_gb = 0.0
        vram_total_gb = 0.0
        gpu_name = ""

        if self._has_nvidia:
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
            "ts": round(time.time(), 2),
            "cpu": round(cpu_pct, 1),
            "gpu": round(gpu_pct, 1) if gpu_pct is not None else None,
            "vram_used": round(vram_used_gb, 2),
            "vram_total": round(vram_total_gb, 1),
            "gpu_name": gpu_name,
        }

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        if psutil is not None:
            try:
                psutil.cpu_percent(interval=None)
            except Exception:
                pass
        with self._lock:
            self._history.append(self.sample_once())

        def _loop():
            while True:
                time.sleep(self._interval)
                try:
                    s = self.sample_once()
                    with self._lock:
                        self._history.append(s)
                except Exception:
                    pass

        threading.Thread(target=_loop, daemon=True, name="telemetry-sampler").start()

    def snapshot(self, provider: str, encoder: str) -> Dict:
        with self._lock:
            samples = list(self._history)
        if not samples:
            samples = [self.sample_once()]
        latest = samples[-1]
        gpu_vals = [s["gpu"] for s in samples if s["gpu"] is not None]
        cpu_vals = [s["cpu"] for s in samples]
        return {
            "provider": provider,
            "encoder": encoder,
            "gpu_name": latest.get("gpu_name") or (provider.upper() + " Engine"),
            "latest": latest,
            "gpu_peak": round(max(gpu_vals), 1) if gpu_vals else None,
            "cpu_peak": round(max(cpu_vals), 1) if cpu_vals else 0.0,
            "window_seconds": 1800,
            "samples": [
                {"ts": s["ts"], "cpu": s["cpu"], "gpu": s["gpu"]}
                for s in samples
            ],
        }


# ---------------------------------------------------------------------------
# Roop Subprocess Runner with Real-Time Progress Parsing
# ---------------------------------------------------------------------------

def build_roop_cmd(
    source_paths: List[str],
    target_fp: str,
    output_fp: str,
    execution_provider: str,
    video_encoder: str,
    use_enhancer: bool,
    face_sim_dist: float,
    threads: int,
    skip_nonswap_frame: bool = False,
    use_many_faces: bool = False,
    keep_fps: bool = True,
) -> List[str]:
    processors = ["face_swapper", "face_enhancer"] if use_enhancer else ["face_swapper"]
    all_sources = [p for p in source_paths if p]
    run_py = os.path.join(SCRIPT_DIR, "run.py")
    cmd = [
        sys.executable,
        "-u",
        run_py,
        "--execution-provider", execution_provider,
        "-s", all_sources[0],
        "-t", target_fp,
        "-o", output_fp,
        "--similar-face-distance", str(face_sim_dist),
        "--execution-threads", str(int(threads)),
        "--temp-frame-format", "jpg",
        "--temp-frame-quality", "0",
        "--output-video-encoder", video_encoder,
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


def run_roop_subprocess(
    cmd: List[str],
    use_enhancer: bool = False,
    progress_cb=None,
    proc_cb=None,
) -> Tuple[int, str]:
    _free_comfyui_vram()
    print("[STUDIO.RUNNER] executing:", " ".join(cmd), flush=True)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    proc = subprocess.Popen(
        cmd,
        cwd=SCRIPT_DIR,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=env,
        start_new_session=True,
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
        if force or (now - last_emit >= 0.25):
            progress_cb(min(max(frac, 0.0), 1.0), desc)
            last_emit = now

    emit(0.02, "加载模型并校验源人脸...", force=True)

    log_lines: List[str] = []
    buf = ""
    assert proc.stdout is not None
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
                emit(0.05, "流式并行处理中（解码 → GPU 换脸 → 硬件编码）...", force=True)
            elif "Extracting frames" in line:
                stage = "extract"
                emit(0.05, f"步骤 1/{total_steps}: 抽帧中 (ffmpeg)...", force=True)
            elif "[ROOP.FACE-SWAPPER] Progressing" in line and not streaming_mode:
                stage = "swap"
                emit(swap_range[0], f"步骤 2/{total_steps}: 逐帧换脸中...", force=True)
            elif "[ROOP.FACE-ENHANCER] Progressing" in line and not streaming_mode:
                stage = "enhance"
                emit(enh_range[0], f"步骤 3/{total_steps}: 面部增强 (GFPGAN)...", force=True)
            elif "Creating video" in line:
                stage = "encode"
                step_idx = 4 if use_enhancer else 3
                emit(0.92 if use_enhancer else 0.90, f"步骤 {step_idx}/{total_steps}: 合成视频...", force=True)
            elif "Restoring audio" in line or "Skipping audio" in line:
                stage = "audio"
                emit(0.97, "合并原视频音轨...", force=True)
            elif "Cleaning temporary resources" in line:
                stage = "clean"
                emit(0.99, "清理临时文件...", force=True)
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
                        desc = f"{cur}/{tot} 帧 ({ratio * 100:.1f}%) · {timing}{rate_str}"
                    elif stage == "swap":
                        frac = swap_range[0] + (swap_range[1] - swap_range[0]) * ratio
                        desc = f"换脸 {cur}/{tot} 帧 ({ratio * 100:.1f}%) · {timing}{rate_str}"
                    else:
                        frac = enh_range[0] + (enh_range[1] - enh_range[0]) * ratio
                        desc = f"增强 {cur}/{tot} 帧 ({ratio * 100:.1f}%) · {timing}{rate_str}"
                    emit(frac, desc)

    if buf.strip():
        log_lines.append(buf.strip())
        print(buf.strip(), flush=True)

    returncode = proc.wait()
    if returncode == 0:
        emit(1.0, "处理完成", force=True)
    return returncode, "\n".join(log_lines)


def terminate_process_group(proc: subprocess.Popen) -> None:
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGTERM)
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Studio Core Context (Assets, SQLite Index, Queue, Telemetry)
# ---------------------------------------------------------------------------

class StudioContext:
    RETENTION_SECONDS = 24 * 3600

    def __init__(
        self,
        data_dir: Optional[str] = None,
        provider: Optional[str] = None,
        threads: int = 4,
        auth_header: Optional[str] = None,
        wan_url: Optional[str] = None,
    ):
        self.data_dir = os.path.abspath(data_dir or SCRIPT_DIR)
        self.heads_dir = os.path.join(self.data_dir, "heads")
        self.inputs_dir = os.path.join(self.data_dir, "inputs")
        self.outputs_dir = os.path.join(self.data_dir, "outputs")
        for d in (self.heads_dir, self.inputs_dir, self.outputs_dir):
            os.makedirs(d, exist_ok=True)

        self.category_dirs: Dict[str, str] = {
            "outputs": self.outputs_dir,
            "inputs": self.inputs_dir,
            "heads": self.heads_dir,
        }

        drive_cache_dir = "/content/drive/MyDrive/roop_cache"
        if data_dir is None and os.path.isdir(drive_cache_dir):
            self.db_path = os.path.join(drive_cache_dir, "roop_assets.db")
        else:
            self.db_path = os.path.join(self.data_dir, "roop_assets.db")

        self.asset_db = AssetHashDB(self.db_path)

        # Keep staging temp files on local /tmp (fast SSD, never Drive FUSE)
        self.staging_root = os.path.join(tempfile.gettempdir(), f"roop_studio_staging_{os.getpid()}")
        os.makedirs(self.staging_root, exist_ok=True)

        self.provider = provider or detect_default_provider()
        self.video_encoder = detect_default_encoder(self.provider)
        self.default_threads = int(threads)
        self.auth_header = auth_header

        raw_wan = wan_url if wan_url is not None else os.environ.get("WAN_BACKEND_URL", "http://127.0.0.1:7860")
        raw_wan = (raw_wan or "").strip().rstrip("/")
        self.wan_url: Optional[str] = None if raw_wan.lower() in ("", "none", "off", "disabled") else raw_wan
        self._wan_offline_until: float = 0.0

        self.telemetry = TelemetrySampler()
        self.telemetry.start()

        # Thumbnail LRU cache (key=(abs_path, mtime), value=jpeg bytes)
        self._thumb_lock = threading.Lock()
        self._thumb_cache: Dict[Tuple[str, float], bytes] = {}

        # Ephemeral zip downloads for asset library batch export (stored in /tmp staging)
        self._dl_lock = threading.Lock()
        self._temp_downloads: Dict[str, Tuple[str, str, float]] = {}

        # Queue state
        self._q_lock = threading.Lock()
        self._q_event = threading.Event()
        self._jobs: List[Dict] = []
        self._seq = 0
        self._active_proc: Optional[subprocess.Popen] = None
        self._active_job_id: Optional[str] = None
        self._worker_started = False

        # Start incremental SQLite sync in background
        threading.Thread(
            target=self._initial_sync,
            daemon=True,
            name="asset-db-sync",
        ).start()

    def _initial_sync(self) -> None:
        try:
            res = self.asset_db.sync_directories(self.category_dirs, ASSET_EXTS)
            print("[ASSET_DB] Sync complete:", res, flush=True)
        except Exception as exc:
            print(f"[ASSET_DB] Sync warning: {exc}", flush=True)

    def ensure_worker(self) -> None:
        with self._q_lock:
            if self._worker_started:
                return
            self._worker_started = True
        threading.Thread(target=self._worker_loop, daemon=True, name="queue-worker").start()

    # -- Asset helpers ------------------------------------------------------

    def resolve_asset_path(self, category: str, rel_path: str) -> Optional[str]:
        base = self.category_dirs.get(category)
        if not base or not rel_path:
            return None
        cleaned = rel_path.lstrip("/\\")
        full = os.path.normpath(os.path.join(base, cleaned))
        if not is_within_dir(full, base):
            return None
        return full

    def list_subfolders(self, category: str) -> List[str]:
        base = self.category_dirs.get(category, self.outputs_dir)
        folders = ["."]
        if os.path.isdir(base):
            for root, dirs, _ in os.walk(base):
                dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d != "temp")
                for d in dirs:
                    rel = os.path.relpath(os.path.join(root, d), base).replace("\\", "/")
                    folders.append(rel)
        return folders

    def _head_lookup(self) -> Tuple[Dict[str, Tuple[str, Optional[str]]], List[Tuple[str, str]]]:
        """Return (lower_stem -> (canonical_stem, thumb_url), sorted_by_len_desc [(lower_stem, canonical_stem)])."""
        by_lower: Dict[str, Tuple[str, Optional[str]]] = {}
        if os.path.isdir(self.heads_dir):
            for root, dirs, files in os.walk(self.heads_dir):
                dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d != "temp")
                for fname in sorted(files):
                    if fname.startswith("."):
                        continue
                    ext = Path(fname).suffix.lower()
                    if ext not in IMAGE_EXTS:
                        continue
                    stem = Path(fname).stem
                    rel_p = os.path.relpath(os.path.join(root, fname), self.heads_dir).replace("\\", "/")
                    low = stem.lower()
                    if low not in by_lower:
                        by_lower[low] = (stem, build_file_url("heads", rel_p, thumb=True))
        sorted_stems = sorted(((k, v[0]) for k, v in by_lower.items()), key=lambda x: len(x[0]), reverse=True)
        return by_lower, sorted_stems

    def _infer_source_head(
        self,
        rel_dir: str,
        fname: str,
        by_lower: Dict[str, Tuple[str, Optional[str]]],
        sorted_stems: List[Tuple[str, str]],
    ) -> Tuple[str, int]:
        # 1) First-level subfolder matches a known head stem (scheme 2 directory layout)
        if rel_dir and rel_dir != ".":
            top_dir = rel_dir.split("/")[0]
            if top_dir.lower() in by_lower:
                return by_lower[top_dir.lower()][0], 1

        # 2) Longest prefix match against known heads/ stems (covers legacy outputs)
        low_name = fname.lower()
        for low_stem, canon in sorted_stems:
            if low_name.startswith(low_stem + "_"):
                rest = low_name[len(low_stem) + 1:]
                m_avg = re.match(r"avg(\d+)_", rest)
                cnt = int(m_avg.group(1)) if m_avg else 1
                return canon, cnt

        # 3) Fallback: explicit _avgN_ pattern even if head was later deleted
        m_legacy_avg = re.match(r"^(.+?)_avg(\d+)_", fname)
        if m_legacy_avg:
            return m_legacy_avg.group(1), int(m_legacy_avg.group(2))

        return "", 0

    def scan_assets(self, category: str, folder: str = "all", query: str = "") -> List[Dict]:
        base = self.category_dirs.get(category)
        if not base or not os.path.isdir(base):
            return []
        q_low = (query or "").strip().lower()
        is_outputs = category == "outputs"
        meta_map: Dict[str, Tuple[str, int]] = self.asset_db.get_source_meta_map("outputs") if is_outputs else {}
        head_by_lower, head_sorted = self._head_lookup() if is_outputs else ({}, [])

        items: List[Dict] = []
        for root, dirs, files in os.walk(base):
            dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d != "temp")
            rel_dir = os.path.relpath(root, base).replace("\\", "/")
            if folder and folder != "all" and rel_dir != folder:
                continue
            for fname in files:
                if fname.startswith("."):
                    continue
                ext = Path(fname).suffix.lower()
                if ext not in ASSET_EXTS:
                    continue
                full_p = os.path.join(root, fname)
                try:
                    st = os.stat(full_p)
                except OSError:
                    continue
                rel_p = os.path.relpath(full_p, base).replace("\\", "/")
                source_head = ""
                source_count = 0
                source_head_thumb = None
                if is_outputs:
                    if rel_p in meta_map:
                        source_head, source_count = meta_map[rel_p]
                    else:
                        source_head, source_count = self._infer_source_head(rel_dir, fname, head_by_lower, head_sorted)
                    if source_head and source_head.lower() in head_by_lower:
                        source_head_thumb = head_by_lower[source_head.lower()][1]

                if q_low and q_low not in fname.lower() and q_low not in rel_dir.lower() and q_low not in source_head.lower():
                    continue
                norm_meta = read_norm_meta(full_p) if category == "heads" else None
                kind = classify_ext(ext)
                items.append({
                    "category": category,
                    "rel_path": rel_p,
                    "name": fname,
                    "folder": rel_dir,
                    "kind": kind,
                    "ext": ext.lstrip(".").upper(),
                    "size_bytes": st.st_size,
                    "size_mb": round(st.st_size / (1024 * 1024), 2),
                    "mtime": st.st_mtime,
                    "mtime_str": format_mtime(st.st_mtime),
                    "url": build_file_url(category, rel_p),
                    "thumb_url": build_file_url(category, rel_p, thumb=True) if kind == "image" else None,
                    "download_url": build_file_url(category, rel_p, download=True),
                    "source_head": source_head,
                    "source_count": source_count,
                    "source_head_thumb": source_head_thumb,
                    "is_norm": bool(norm_meta),
                    "norm_count": norm_meta["norm_count"] if norm_meta else 0,
                    "avg_similarity": norm_meta["avg_similarity"] if norm_meta else None,
                    "norm_sources": norm_meta["norm_sources"] if norm_meta else [],
                })
        items.sort(key=lambda x: x["mtime"], reverse=True)
        return items

    def list_heads(self) -> List[Dict]:
        items = [it for it in self.scan_assets("heads", "all") if it["kind"] == "image"]
        items.sort(key=lambda x: x["rel_path"].lower())
        return items

    def resolve_output_dir(self, folder_name: str) -> str:
        cleaned = (folder_name or ".").strip().strip("/\\")
        if not cleaned or cleaned == ".":
            os.makedirs(self.outputs_dir, exist_ok=True)
            return self.outputs_dir
        parts = [sanitize_name(p) for p in cleaned.replace("\\", "/").split("/") if p.strip()]
        out_dir = os.path.join(self.outputs_dir, *parts)
        if not is_within_dir(out_dir, self.outputs_dir):
            return self.outputs_dir
        os.makedirs(out_dir, exist_ok=True)
        return out_dir

    def get_thumbnail_bytes(self, abs_path: str) -> Optional[bytes]:
        if Image is None:
            return None
        try:
            st = os.stat(abs_path)
        except OSError:
            return None
        key = (abs_path, st.st_mtime)
        with self._thumb_lock:
            cached = self._thumb_cache.get(key)
        if cached is not None:
            return cached
        try:
            with Image.open(abs_path) as im:
                im = ImageOps.exif_transpose(im)
                if im.mode not in ("RGB", "L"):
                    im = im.convert("RGB")
                elif im.mode == "L":
                    im = im.convert("RGB")
                im.thumbnail((420, 420), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=84, optimize=True)
                data = buf.getvalue()
        except Exception:
            return None
        with self._thumb_lock:
            if len(self._thumb_cache) > 256:
                self._thumb_cache.clear()
            self._thumb_cache[key] = data
        return data

    def get_auto_stop_info(self) -> Optional[Dict]:
        meta_path = os.environ.get("ROOP_AUTO_STOP_META", "/content/auto_stop_meta.json")
        if not os.path.isfile(meta_path):
            return None
        try:
            with open(meta_path, "r", encoding="utf-8") as fp:
                raw = json.load(fp)
            stop_at = float(raw.get("stop_at", 0))
            started_at = float(raw.get("started_at", 0))
            total_sec = float(raw.get("total_seconds") or max(stop_at - started_at, 1.0))
            if stop_at <= 0:
                return None
            now = time.time()
            remaining = max(0.0, stop_at - now)
            return {
                "started_at": started_at,
                "stop_at": stop_at,
                "total_seconds": total_sec,
                "remaining_seconds": round(remaining, 1),
                "stop_at_str": raw.get("stop_at_str") or "",
            }
        except Exception:
            return None

    def update_auto_stop(self, payload: Dict) -> Dict:
        meta_path = os.environ.get("ROOP_AUTO_STOP_META", "/content/auto_stop_meta.json")
        now = time.time()
        cur = self.get_auto_stop_info()
        tz8 = timezone(timedelta(hours=8))

        started_at = cur["started_at"] if cur else now
        stop_at = cur["stop_at"] if cur else (now + 3 * 3600)
        total_sec = cur["total_seconds"] if cur else 3 * 3600

        if "delta_hours" in payload and payload["delta_hours"] is not None:
            delta_h = float(payload["delta_hours"])
            base_stop = max(stop_at, now)
            new_stop = base_stop + delta_h * 3600.0
            if new_stop < now + 60.0:
                new_stop = now + 60.0
            stop_at = new_stop
            total_sec = max(total_sec, stop_at - started_at, 60.0)
        elif "value" in payload and str(payload["value"]).strip():
            raw_val = str(payload["value"]).strip()
            m_time = re.match(r"^(\d{1,2}):(\d{2})(?::(\d{2}))?$", raw_val)
            if m_time:
                hh, mm, ss = int(m_time.group(1)), int(m_time.group(2)), int(m_time.group(3) or 0)
                if not (0 <= hh <= 23 and 0 <= mm <= 59 and 0 <= ss <= 59):
                    raise ValueError("时间格式无效，请输入 00:00 ~ 23:59")
                now_dt = datetime.fromtimestamp(now, tz=tz8)
                target_dt = now_dt.replace(hour=hh, minute=mm, second=ss, microsecond=0)
                if target_dt.timestamp() <= now + 30:
                    target_dt = target_dt + timedelta(days=1)
                stop_at = target_dt.timestamp()
                started_at = now
                total_sec = max(stop_at - now, 60.0)
            else:
                cleaned = raw_val.lower().rstrip("h小时").strip()
                try:
                    hours = float(cleaned)
                except ValueError:
                    raise ValueError("请输入小时数（如 1.5）或具体时刻（如 04:30）")
                if hours <= 0 or hours > 24:
                    raise ValueError("定时范围需在 0.02 ~ 24 小时之间")
                stop_at = max(now + 60.0, now + hours * 3600.0)
                started_at = now
                total_sec = max(stop_at - now, 60.0)
        else:
            raise ValueError("缺少时间调整参数")

        stop_dt = datetime.fromtimestamp(stop_at, tz=tz8)
        stop_at_str = stop_dt.strftime("%Y-%m-%d %H:%M:%S (UTC+8)")
        data = {
            "started_at": started_at,
            "stop_at": stop_at,
            "total_seconds": round(total_sec, 1),
            "stop_at_str": stop_at_str,
        }
        os.makedirs(os.path.dirname(os.path.abspath(meta_path)), exist_ok=True)
        with open(meta_path, "w", encoding="utf-8") as fp:
            json.dump(data, fp)
        return self.get_auto_stop_info() or data

    def status_payload(self) -> Dict:
        heads = self.list_heads()
        n_inputs = len(self.scan_assets("inputs", "all"))
        n_outputs = len(self.scan_assets("outputs", "all"))
        return {
            "provider": self.provider,
            "encoder": self.video_encoder,
            "default_threads": self.default_threads,
            "default_face_sim_dist": DEFAULT_FACE_SIM_DIST,
            "counts": {
                "heads": len(heads),
                "inputs": n_inputs,
                "outputs": n_outputs,
                "indexed": self.asset_db.count_files(),
            },
            "heads": heads,
            "output_folders": self.list_subfolders("outputs"),
        }

    # -- Hash check & streaming upload --------------------------------------

    def check_hashes(self, items: List[Dict], categories: Optional[List[str]] = None) -> List[Dict]:
        results = []
        valid_cats = [c for c in (categories or []) if c in self.category_dirs] or None
        for it in items:
            sha = (it.get("sha256") or "").strip().lower()
            hit = self.asset_db.find_by_hash(sha256=sha, categories=valid_cats) if sha else None
            if hit and os.path.isfile(hit["abs_path"]) and hit["category"] in self.category_dirs:
                cat = hit["category"]
                rel = hit["rel_path"].replace("\\", "/")
                ext = Path(rel).suffix.lower()
                kind = classify_ext(ext)
                results.append({
                    "hit": True,
                    "category": cat,
                    "rel_path": rel,
                    "name": os.path.basename(rel),
                    "kind": kind,
                    "ext": ext.lstrip(".").upper(),
                    "size_bytes": hit["size_bytes"],
                    "url": build_file_url(cat, rel),
                    "thumb_url": build_file_url(cat, rel, thumb=True) if kind == "image" else None,
                    "download_url": build_file_url(cat, rel, download=True),
                })
            else:
                results.append({"hit": False})
        return results

    def save_uploaded_stream(
        self,
        rfile,
        content_length: int,
        filename: str,
        category: str = "inputs",
        subfolder: str = ".",
    ) -> Dict:
        if category not in ("inputs", "heads"):
            category = "inputs"
        base_dir = self.category_dirs[category]

        raw_name = os.path.basename(filename or "upload.bin")
        ext = Path(raw_name).suffix.lower()
        stem = sanitize_name(Path(raw_name).stem, fallback="media")
        if ext not in IMAGE_EXTS and ext not in VIDEO_EXTS:
            raise ValueError(f"不支持的文件格式: {ext or '未知'}（仅支持常见图片或视频）")
        if category == "heads" and ext not in IMAGE_EXTS:
            raise ValueError("人物头像仅支持图片格式 (jpg/png/webp/bmp)")

        # Stream to local /tmp first while computing MD5 & SHA-256
        h_md5 = hashlib.md5()
        h_sha256 = hashlib.sha256()
        total_read = 0
        fd, tmp_path = tempfile.mkstemp(prefix="roop_up_", suffix=ext, dir=self.staging_root)
        try:
            with os.fdopen(fd, "wb") as out_f:
                remaining = content_length
                while remaining > 0:
                    chunk_size = min(1024 * 1024, remaining)
                    chunk = rfile.read(chunk_size)
                    if not chunk:
                        break
                    out_f.write(chunk)
                    h_md5.update(chunk)
                    h_sha256.update(chunk)
                    total_read += len(chunk)
                    remaining -= len(chunk)

            if total_read == 0:
                raise ValueError("上传文件内容为空")

            md5_hex = h_md5.hexdigest()
            sha_hex = h_sha256.hexdigest()

            # Server-side dedup check (covers non-HTTPS / skipped client hash)
            dedup_cats = ["heads"] if category == "heads" else ["inputs", "outputs", "heads"]
            existing = self.asset_db.find_by_hash(sha256=sha_hex, categories=dedup_cats)
            if existing and os.path.isfile(existing["abs_path"]) and existing["category"] in self.category_dirs:
                os.remove(tmp_path)
                cat = existing["category"]
                rel = existing["rel_path"].replace("\\", "/")
                kind = classify_ext(Path(rel).suffix.lower())
                return {
                    "ok": True,
                    "deduplicated": True,
                    "category": cat,
                    "rel_path": rel,
                    "name": os.path.basename(rel),
                    "kind": kind,
                    "ext": Path(rel).suffix.lstrip(".").upper(),
                    "size_bytes": existing["size_bytes"],
                    "sha256": sha_hex,
                    "md5": md5_hex,
                    "url": build_file_url(cat, rel),
                    "thumb_url": build_file_url(cat, rel, thumb=True) if kind == "image" else None,
                    "download_url": build_file_url(cat, rel, download=True),
                }

            # Move into destination category directory
            if subfolder and subfolder not in (".", "/"):
                parts = [sanitize_name(p) for p in subfolder.replace("\\", "/").split("/") if p.strip()]
                target_dir = os.path.join(base_dir, *parts)
                if not is_within_dir(target_dir, base_dir):
                    target_dir = base_dir
            else:
                target_dir = base_dir
            os.makedirs(target_dir, exist_ok=True)

            dst = os.path.join(target_dir, f"{stem}{ext}")
            if os.path.exists(dst):
                ts = datetime.now().strftime("%H%M%S")
                dst = os.path.join(target_dir, f"{stem}_{ts}{ext}")

            shutil.move(tmp_path, dst)
            self.asset_db.register_file(dst, category, base_dir, md5=md5_hex, sha256=sha_hex)
            rel = os.path.relpath(dst, base_dir).replace("\\", "/")
            kind = classify_ext(ext)
            return {
                "ok": True,
                "deduplicated": False,
                "category": category,
                "rel_path": rel,
                "name": os.path.basename(dst),
                "kind": kind,
                "ext": ext.lstrip(".").upper(),
                "size_bytes": total_read,
                "sha256": sha_hex,
                "md5": md5_hex,
                "url": build_file_url(category, rel),
                "thumb_url": build_file_url(category, rel, thumb=True) if kind == "image" else None,
                "download_url": build_file_url(category, rel, download=True),
            }
        except Exception:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            raise

    # -- Asset Library mutations (always synced with SQLite) ----------------

    def create_folder(self, category: str, name: str) -> str:
        base = self.category_dirs.get(category)
        if not base:
            raise ValueError("无效的资产分类")
        cleaned = sanitize_name(name, fallback="")
        if not cleaned:
            raise ValueError("请输入有效的文件夹名称")
        target = os.path.join(base, cleaned)
        if not is_within_dir(target, base):
            raise ValueError("非法文件夹路径")
        os.makedirs(target, exist_ok=True)
        return cleaned

    def move_assets(self, category: str, rel_paths: List[str], dest_folder: str) -> int:
        base = self.category_dirs.get(category)
        if not base:
            raise ValueError("无效的资产分类")
        if not rel_paths:
            raise ValueError("请先选择要移动的文件")
        dest_dir = base if dest_folder in ("", ".", None) else os.path.join(base, dest_folder.lstrip("/\\"))
        if not is_within_dir(dest_dir, base):
            raise ValueError("目标文件夹路径非法")
        os.makedirs(dest_dir, exist_ok=True)

        moved = 0
        for rel in rel_paths:
            src = self.resolve_asset_path(category, rel)
            if not src or not os.path.isfile(src):
                continue
            dst = os.path.join(dest_dir, os.path.basename(src))
            if os.path.abspath(src) == os.path.abspath(dst):
                continue
            if os.path.exists(dst):
                stem, ext = os.path.splitext(os.path.basename(src))
                dst = os.path.join(dest_dir, f"{stem}_{datetime.now().strftime('%H%M%S')}{ext}")
            shutil.move(src, dst)
            src_emb = companion_emb_path(src)
            if os.path.isfile(src_emb):
                shutil.move(src_emb, companion_emb_path(dst))
            self.asset_db.move_file(src, dst, category, base)
            moved += 1
        return moved

    def rename_asset(self, category: str, rel_path: str, new_name: str) -> str:
        base = self.category_dirs.get(category)
        if not base:
            raise ValueError("无效的资产分类")
        src = self.resolve_asset_path(category, rel_path)
        if not src or not os.path.isfile(src):
            raise ValueError("源文件不存在")
        cleaned = sanitize_name(new_name, fallback="")
        if not cleaned:
            raise ValueError("请输入新文件名")
        orig_ext = Path(src).suffix
        if not Path(cleaned).suffix and orig_ext:
            cleaned += orig_ext
        dst = os.path.join(os.path.dirname(src), cleaned)
        if not is_within_dir(dst, base):
            raise ValueError("新文件名非法")
        if os.path.exists(dst) and os.path.abspath(dst) != os.path.abspath(src):
            raise ValueError(f"同名文件已存在：{cleaned}")
        if os.path.abspath(dst) != os.path.abspath(src):
            os.rename(src, dst)
            src_emb = companion_emb_path(src)
            if os.path.isfile(src_emb):
                os.rename(src_emb, companion_emb_path(dst))
            self.asset_db.move_file(src, dst, category, base)
        return os.path.relpath(dst, base).replace("\\", "/")

    def delete_assets(self, category: str, rel_paths: List[str]) -> int:
        base = self.category_dirs.get(category)
        if not base:
            raise ValueError("无效的资产分类")
        if not rel_paths:
            raise ValueError("请先选择要删除的文件")
        deleted = 0
        for rel in rel_paths:
            src = self.resolve_asset_path(category, rel)
            if src and os.path.isfile(src):
                os.remove(src)
                src_emb = companion_emb_path(src)
                if os.path.isfile(src_emb):
                    try:
                        os.remove(src_emb)
                    except OSError:
                        pass
                self.asset_db.remove_file(src)
                deleted += 1
        return deleted

    def pack_assets_zip(self, category: str, rel_paths: List[str]) -> Dict:
        base = self.category_dirs.get(category)
        if not base:
            raise ValueError("无效的资产分类")
        resolved: List[Tuple[str, str]] = []
        for rel in rel_paths or []:
            fp = self.resolve_asset_path(category, rel)
            if fp and os.path.isfile(fp):
                norm_rel = os.path.relpath(fp, base).replace("\\", "/")
                resolved.append((fp, norm_rel))
        if not resolved:
            raise ValueError("请先选择要下载的文件")

        if len(resolved) == 1:
            fp, norm_rel = resolved[0]
            return {
                "ok": True,
                "single": True,
                "count": 1,
                "name": os.path.basename(fp),
                "download_url": build_file_url(category, norm_rel, download=True),
            }

        # Prune expired temp zips (>30 min)
        now = time.time()
        with self._dl_lock:
            expired = [k for k, v in self._temp_downloads.items() if now - v[2] > 1800]
            for k in expired:
                old_fp = self._temp_downloads.pop(k)[0]
                try:
                    if os.path.exists(old_fp):
                        os.remove(old_fp)
                except OSError:
                    pass

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        zip_name = f"roop_{category}_{len(resolved)}files_{ts}.zip"
        token = hashlib.sha256(f"{zip_name}:{now}:{os.getpid()}".encode()).hexdigest()[:16]
        zip_path = os.path.join(self.staging_root, f"dl_{token}_{zip_name}")

        used_arcnames = set()
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as zf:
            for fp, norm_rel in resolved:
                arc = norm_rel
                if arc in used_arcnames:
                    stem, ext = os.path.splitext(arc)
                    arc = f"{stem}_{len(used_arcnames)}{ext}"
                used_arcnames.add(arc)
                zf.write(fp, arcname=arc)

        with self._dl_lock:
            self._temp_downloads[token] = (zip_path, zip_name, now)

        return {
            "ok": True,
            "single": False,
            "count": len(resolved),
            "name": zip_name,
            "download_url": f"/api/temp-download/{token}",
        }

    def get_temp_download(self, token: str) -> Optional[Tuple[str, str]]:
        with self._dl_lock:
            entry = self._temp_downloads.get(token)
        if not entry or not os.path.isfile(entry[0]):
            return None
        return entry[0], entry[1]

    def save_head_copy(self, category: str, rel_path: str, character_name: str) -> Dict:
        src = self.resolve_asset_path(category, rel_path)
        if not src or not os.path.isfile(src):
            raise ValueError("请先选择一张有效的人物头像")
        ext = Path(src).suffix.lower()
        if ext not in IMAGE_EXTS:
            raise ValueError("仅支持保存图片格式到人物库")
        safe = sanitize_name(character_name or Path(src).stem, fallback="character")
        dst = os.path.join(self.heads_dir, f"{safe}{ext}")
        if os.path.abspath(src) != os.path.abspath(dst):
            shutil.copy2(src, dst)
        self.asset_db.register_file(dst, "heads", self.heads_dir)
        new_rel = os.path.relpath(dst, self.heads_dir).replace("\\", "/")
        return {
            "category": "heads",
            "rel_path": new_rel,
            "name": os.path.basename(dst),
            "url": build_file_url("heads", new_rel),
            "thumb_url": build_file_url("heads", new_rel, thumb=True),
        }

    def save_norm_head(self, source_refs: List[Dict], name: str = "") -> Dict:
        """Compute L2-normalized averaged face embedding from multiple images and persist as a reusable head asset."""
        source_paths: List[str] = []
        source_rels: List[str] = []
        for ref in source_refs or []:
            if not isinstance(ref, dict):
                continue
            cat = str(ref.get("category") or "heads")
            rel = str(ref.get("rel_path") or "")
            fp = self.resolve_asset_path(cat, rel)
            if fp and os.path.isfile(fp) and fp not in source_paths:
                source_paths.append(fp)
                source_rels.append(f"{cat}/{rel}")

        if len(source_paths) < 2:
            raise ValueError("请至少选择 2 张人脸参考图（如正脸 + 左右 30° 侧脸）再生成平均脸资产")

        today = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d")
        default_base = f"{Path(source_paths[0]).stem}_norm_{today}"
        safe_name = sanitize_name(name or default_base, fallback=default_base)
        if safe_name.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
            safe_name = Path(safe_name).stem

        # Run embedding extraction in a short-lived subprocess so Studio server never holds GPU VRAM
        helper_code = (
            "import json, sys\n"
            "import roop.globals\n"
            "from roop.face_analyser import compute_average_embedding_stats\n"
            "provider = sys.argv[1]\n"
            "paths = sys.argv[2:]\n"
            "roop.globals.execution_providers = ['CUDAExecutionProvider'] if provider == 'cuda' else ['CPUExecutionProvider']\n"
            "face, details, mean_cos = compute_average_embedding_stats(paths)\n"
            "if face is None:\n"
            "    print(json.dumps({'ok': False, 'error': '未在所选参考图中检测到有效人脸'}))\n"
            "    sys.exit(0)\n"
            "print('__NORM_RESULT__' + json.dumps({\n"
            "    'ok': True,\n"
            "    'embedding': [float(x) for x in face.normed_embedding.tolist()],\n"
            "    'details': details,\n"
            "    'mean_cos': round(float(mean_cos), 4),\n"
            "    'count': len(details),\n"
            "}))\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", helper_code, self.provider, *source_paths],
            cwd=SCRIPT_DIR,
            capture_output=True,
            text=True,
            timeout=120,
        )
        result_line = None
        for line in (proc.stdout or "").splitlines():
            if line.startswith("__NORM_RESULT__"):
                result_line = line[len("__NORM_RESULT__"):]
        if not result_line:
            err_tail = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip().splitlines()
            raise ValueError(f"计算平均脸向量失败: {err_tail[-1] if err_tail else f'exit={proc.returncode}'}")

        res_data = json.loads(result_line)
        if not res_data.get("ok"):
            raise ValueError(res_data.get("error") or "计算平均脸向量失败")

        dst_jpg = os.path.join(self.heads_dir, f"{safe_name}.jpg")
        dst_emb = companion_emb_path(dst_jpg)
        build_collage_cover(source_paths, dst_jpg, size=600)

        emb_payload = {
            "version": 1,
            "name": safe_name,
            "created_at": datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S (UTC+8)"),
            "count": res_data["count"],
            "avg_similarity": res_data["mean_cos"],
            "similarities": res_data["details"],
            "sources": source_rels,
            "embedding": res_data["embedding"],
        }
        with open(dst_emb, "w", encoding="utf-8") as fp:
            json.dump(emb_payload, fp, ensure_ascii=False)

        self.asset_db.register_file(dst_jpg, "heads", self.heads_dir)
        new_rel = os.path.relpath(dst_jpg, self.heads_dir).replace("\\", "/")
        return {
            "category": "heads",
            "rel_path": new_rel,
            "name": os.path.basename(dst_jpg),
            "url": build_file_url("heads", new_rel),
            "thumb_url": build_file_url("heads", new_rel, thumb=True),
            "is_norm": True,
            "norm_count": res_data["count"],
            "avg_similarity": res_data["mean_cos"],
            "similarities": res_data["details"],
            "norm_sources": source_rels,
        }

    # -- FIFO Job Queue Manager ---------------------------------------------

    def _stage_copy(self, src_fp: str, job_dir: str, prefix: str) -> str:
        os.makedirs(job_dir, exist_ok=True)
        dst = os.path.join(job_dir, f"{prefix}{os.path.basename(src_fp)}")
        if os.path.abspath(src_fp) != os.path.abspath(dst):
            shutil.copy2(src_fp, dst)
        src_emb = companion_emb_path(src_fp)
        if os.path.isfile(src_emb):
            dst_emb = companion_emb_path(dst)
            if os.path.abspath(src_emb) != os.path.abspath(dst_emb):
                shutil.copy2(src_emb, dst_emb)
        return dst

    def enqueue_jobs(self, payload: Dict) -> Dict:
        head_refs = payload.get("head_sources") or []
        target_refs = payload.get("targets") or []

        source_paths: List[str] = []
        for ref in head_refs:
            if isinstance(ref, dict):
                fp = self.resolve_asset_path(ref.get("category", "heads"), ref.get("rel_path", ""))
            else:
                fp = None
            if fp and os.path.isfile(fp) and fp not in source_paths:
                source_paths.append(fp)

        if not source_paths:
            raise ValueError("请先在左侧选择或上传至少一张 AI 人物头像")

        target_paths: List[str] = []
        for ref in target_refs:
            if isinstance(ref, dict):
                fp = self.resolve_asset_path(ref.get("category", "inputs"), ref.get("rel_path", ""))
            else:
                fp = None
            if fp and os.path.isfile(fp):
                ext = Path(fp).suffix.lower()
                if ext in IMAGE_EXTS or ext in VIDEO_EXTS:
                    target_paths.append(fp)

        if not target_paths:
            raise ValueError("请先上传或选择至少一个目标图片或视频")

        output_folder = str(payload.get("output_folder") or ".")
        use_enhancer = bool(payload.get("use_enhancer", False))
        use_many_faces = bool(payload.get("use_many_faces", True))
        keep_fps = bool(payload.get("keep_fps", True))
        skip_nonswap_frame = bool(payload.get("skip_nonswap_frame", False))
        face_sim_dist = float(payload.get("face_sim_dist", DEFAULT_FACE_SIM_DIST))
        threads = max(1, min(24, int(payload.get("threads", self.default_threads))))

        self.ensure_worker()
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        head_base = sanitize_name(Path(source_paths[0]).stem, fallback="head")
        head_stem = head_base + (f"_avg{len(source_paths)}" if len(source_paths) > 1 else "")
        head_label = f"{head_base} · 平均{len(source_paths)}图" if len(source_paths) > 1 else head_base

        # Scheme 2: organize outputs under outputs/<head_base>/ by default
        raw_out_folder = (output_folder or ".").strip().strip("/\\")
        if not raw_out_folder or raw_out_folder == ".":
            effective_out_folder = head_base
        elif raw_out_folder.lower() == head_base.lower() or raw_out_folder.lower().startswith(head_base.lower() + "/"):
            effective_out_folder = raw_out_folder
        else:
            effective_out_folder = f"{head_base}/{raw_out_folder}"
        out_dir = self.resolve_output_dir(effective_out_folder)

        added_ids: List[str] = []
        with self._q_lock:
            for mpath in target_paths:
                self._seq += 1
                job_id = f"#{self._seq}"
                job_stage_dir = os.path.join(self.staging_root, f"job_{self._seq}_{ts}")
                staged_sources = [self._stage_copy(sp, job_stage_dir, f"src{i}_") for i, sp in enumerate(source_paths)]
                staged_target = self._stage_copy(mpath, job_stage_dir, "tgt_")

                mname = os.path.basename(mpath)
                ext = Path(mpath).suffix.lower()
                target_stem = Path(mpath).stem

                if ext in IMAGE_EXTS:
                    kind = "image"
                    output_fp = os.path.join(out_dir, f"{head_stem}_{target_stem}_{ts}_{self._seq}_swap.jpeg")
                    cmd = build_roop_cmd(
                        source_paths=staged_sources,
                        target_fp=staged_target,
                        output_fp=output_fp,
                        execution_provider=self.provider,
                        video_encoder=self.video_encoder,
                        use_enhancer=use_enhancer,
                        face_sim_dist=face_sim_dist,
                        threads=threads,
                        skip_nonswap_frame=False,
                        use_many_faces=use_many_faces,
                        keep_fps=False,
                    )
                else:
                    kind = "video"
                    output_fp = os.path.join(out_dir, f"{head_stem}_{target_stem}_{ts}_{self._seq}_swap.mp4")
                    cmd = build_roop_cmd(
                        source_paths=staged_sources,
                        target_fp=staged_target,
                        output_fp=output_fp,
                        execution_provider=self.provider,
                        video_encoder=self.video_encoder,
                        use_enhancer=use_enhancer,
                        face_sim_dist=face_sim_dist,
                        threads=threads,
                        skip_nonswap_frame=skip_nonswap_frame,
                        use_many_faces=use_many_faces,
                        keep_fps=keep_fps,
                    )

                head_names = [os.path.basename(sp) for sp in source_paths]
                head_disp = head_names[0] if len(head_names) == 1 else f"{head_names[0]} (+{len(head_names) - 1})"
                job_summary = f"[换脸] {head_disp} -> {mname}"
                param_parts = [
                    f"相似度 {face_sim_dist}",
                    "GFPGAN 增强" if use_enhancer else "标准换脸",
                    self.video_encoder if kind == "video" else "JPEG",
                    f"{threads} 线程",
                ]
                job_detail = {
                    "tag": "换脸",
                    "summary": job_summary,
                    "inputs": [
                        {"label": "人物源", "value": ", ".join(head_names)},
                        {"label": "目标素材", "value": mname},
                    ],
                    "params": " · ".join(param_parts),
                    "prompt": "",
                }

                self._jobs.append({
                    "id": job_id,
                    "filename": mname,
                    "kind": kind,
                    "head_base": head_base,
                    "head_count": len(source_paths),
                    "head_label": head_label,
                    "summary": job_summary,
                    "detail": job_detail,
                    "status": "pending",
                    "progress": "排队等待中",
                    "pct": 0.0,
                    "elapsed": "-",
                    "output_fp": output_fp,
                    "stage_dir": job_stage_dir,
                    "cmd": cmd,
                    "use_enhancer": use_enhancer,
                    "cancelled": False,
                    "created_at": time.time(),
                    "finished_at": None,
                    "log_tail": "",
                })
                added_ids.append(job_id)

        if added_ids:
            self._q_event.set()
        return {"added": len(added_ids), "job_ids": added_ids, "queue": self.queue_snapshot()}

    def _next_pending(self) -> Optional[Dict]:
        with self._q_lock:
            for job in self._jobs:
                if job["status"] == "pending" and not job["cancelled"]:
                    job["status"] = "running"
                    job["progress"] = "正在初始化引擎..."
                    job["pct"] = 2.0
                    self._active_job_id = job["id"]
                    return job
        return None

    def _worker_loop(self) -> None:
        while True:
            job = self._next_pending()
            if job is None:
                self._q_event.clear()
                self._q_event.wait(timeout=2.0)
                continue

            t0 = time.monotonic()

            def _cb(frac: float, desc: str, j=job, start_t=t0):
                with self._q_lock:
                    if not j["cancelled"]:
                        j["pct"] = round(min(max(frac * 100.0, 0.0), 100.0), 1)
                        j["progress"] = desc
                        j["elapsed"] = f"{time.monotonic() - start_t:.0f}s"

            def _on_proc(proc: subprocess.Popen):
                with self._q_lock:
                    self._active_proc = proc

            try:
                code, log_text = run_roop_subprocess(
                    job["cmd"],
                    use_enhancer=job["use_enhancer"],
                    progress_cb=_cb,
                    proc_cb=_on_proc,
                )
                elapsed_s = f"{time.monotonic() - t0:.1f}s"
                with self._q_lock:
                    job["elapsed"] = elapsed_s
                    job["finished_at"] = time.time()
                    job["log_tail"] = log_text[-2500:] if log_text else ""
                    if job["cancelled"]:
                        job["status"] = "cancelled"
                        job["progress"] = "用户已中止"
                    elif code == 0 and os.path.isfile(job["output_fp"]):
                        job["status"] = "done"
                        job["pct"] = 100.0
                        rel_out = os.path.relpath(job["output_fp"], self.outputs_dir).replace("\\", "/")
                        job["progress"] = rel_out
                        if is_within_dir(job["output_fp"], self.outputs_dir):
                            job["output_rel"] = rel_out
                            job["output_url"] = build_file_url("outputs", rel_out)
                            job["download_url"] = build_file_url("outputs", rel_out, download=True)
                        try:
                            self.asset_db.register_file(
                                job["output_fp"],
                                "outputs",
                                self.outputs_dir,
                                source_head=job.get("head_base") or "",
                                source_count=job.get("head_count") or 1,
                            )
                        except Exception:
                            pass
                    else:
                        tail = (log_text.splitlines()[-1] if log_text else f"exit={code}")[:120]
                        job["status"] = "failed"
                        job["progress"] = tail
            except Exception as exc:
                with self._q_lock:
                    job["elapsed"] = f"{time.monotonic() - t0:.1f}s"
                    job["finished_at"] = time.time()
                    job["status"] = "cancelled" if job["cancelled"] else "failed"
                    job["progress"] = "用户已中止" if job["cancelled"] else str(exc)[:120]
            finally:
                with self._q_lock:
                    self._active_proc = None
                    self._active_job_id = None
                try:
                    shutil.rmtree(job["stage_dir"], ignore_errors=True)
                except Exception:
                    pass

    def cancel_job(self, job_id: str) -> str:
        proc_to_kill = None
        msg = "未找到对应任务"
        with self._q_lock:
            for job in self._jobs:
                if job["id"] == job_id:
                    if job["status"] == "pending":
                        job["cancelled"] = True
                        job["status"] = "cancelled"
                        job["progress"] = "已取消排队"
                        job["finished_at"] = time.time()
                        shutil.rmtree(job["stage_dir"], ignore_errors=True)
                        msg = f"已取消排队任务 {job_id}"
                    elif job["status"] == "running":
                        job["cancelled"] = True
                        job["progress"] = "正在中止进程..."
                        if self._active_job_id == job_id and self._active_proc is not None:
                            proc_to_kill = self._active_proc
                        msg = f"正在中止任务 {job_id}"
                    else:
                        msg = f"任务 {job_id} 已结束"
                    break
        if proc_to_kill is not None:
            terminate_process_group(proc_to_kill)
        if msg == "未找到对应任务" and self.wan_url:
            wan_msg = self.cancel_wan_job(job_id)
            if wan_msg:
                return wan_msg
        return msg

    def move_job(self, job_id: str, direction: str) -> bool:
        with self._q_lock:
            pending_indices = [i for i, j in enumerate(self._jobs) if j["status"] == "pending"]
            pos = next((idx for idx, li in enumerate(pending_indices) if self._jobs[li]["id"] == job_id), None)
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
        with self._q_lock:
            src_idx = next((i for i, j in enumerate(self._jobs) if j["id"] == src_id and j["status"] == "pending"), None)
            dst_idx = next((i for i, j in enumerate(self._jobs) if j["id"] == dst_id and j["status"] == "pending"), None)
            if src_idx is None or dst_idx is None:
                return False
            item = self._jobs.pop(src_idx)
            self._jobs.insert(dst_idx, item)
            return True

    def cancel_all_pending(self) -> int:
        cnt = 0
        now = time.time()
        with self._q_lock:
            for job in self._jobs:
                if job["status"] == "pending":
                    job["cancelled"] = True
                    job["status"] = "cancelled"
                    job["progress"] = "已批量取消"
                    job["finished_at"] = now
                    shutil.rmtree(job["stage_dir"], ignore_errors=True)
                    cnt += 1

        if self.wan_url:
            try:
                req = urllib.request.Request(
                    f"{self.wan_url}/api/wan/jobs/cancel-pending",
                    data=b"{}",
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=3.0) as resp:
                    data = json.loads(resp.read().decode("utf-8", errors="ignore") or "{}")
                if isinstance(data.get("cancelled"), (int, float)):
                    cnt += int(data["cancelled"])
            except Exception:
                pass
        return cnt

    def clear_finished(self) -> int:
        with self._q_lock:
            before = len(self._jobs)
            self._jobs = [j for j in self._jobs if j["status"] in ("running", "pending")]
            cleared = before - len(self._jobs)

        if self.wan_url:
            try:
                req = urllib.request.Request(
                    f"{self.wan_url}/api/wan/jobs/clear-finished",
                    data=b"{}",
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=3.0) as resp:
                    data = json.loads(resp.read().decode("utf-8", errors="ignore") or "{}")
                if isinstance(data.get("cleared"), (int, float)):
                    cleared += int(data["cleared"])
            except Exception:
                pass
        return cleared

    def _resolve_wan_output_path(self, media_url: str) -> Optional[str]:
        if not media_url or not isinstance(media_url, str):
            return None
        parsed = urllib.parse.urlsplit(media_url)
        path = parsed.path or ""
        wan_root = os.path.join(self.outputs_dir, "wan")
        fp = None
        if path.startswith("/api/wan/media/outputs/"):
            rel = urllib.parse.unquote(path[len("/api/wan/media/outputs/"):]).lstrip("/")
            if rel:
                fp = os.path.join(wan_root, rel)
        elif path == "/api/wan/comfy-view":
            qs = urllib.parse.parse_qs(parsed.query)
            fname = (qs.get("filename") or [""])[0].strip()
            subfolder = (qs.get("subfolder") or [""])[0].strip().strip("/")
            ftype = (qs.get("type") or ["output"])[0].strip().lower()
            if fname and ftype in ("output", "outputs", ""):
                fp = os.path.join(wan_root, subfolder, fname) if subfolder else os.path.join(wan_root, fname)
        if fp and is_within_dir(fp, self.outputs_dir) and os.path.isfile(fp):
            return fp
        return None

    def pack_completed_zip(self) -> Dict:
        now = time.time()
        files: List[str] = []
        seen_real: set = set()

        def _add_file(fp: Optional[str]) -> None:
            if not fp or not os.path.isfile(fp):
                return
            rp = os.path.realpath(fp)
            if rp in seen_real:
                return
            seen_real.add(rp)
            files.append(fp)

        with self._q_lock:
            for j in self._jobs:
                if (
                    j["status"] == "done"
                    and (j["finished_at"] is None or now - j["finished_at"] <= self.RETENTION_SECONDS)
                ):
                    _add_file(j["output_fp"])

        # Include completed Wan / Qwen / MiniMax-H3 outputs within 24h retention
        for wj in self.fetch_wan_jobs():
            if wj.get("status") != "done":
                continue
            ts_ref = wj.get("finished_at") or wj.get("created_at")
            if isinstance(ts_ref, (int, float)) and now - float(ts_ref) > self.RETENTION_SECONDS:
                continue
            candidate_urls: List[str] = []
            for item in (wj.get("outputs") or []):
                if isinstance(item, dict) and item.get("url"):
                    candidate_urls.append(str(item["url"]))
            if wj.get("output_url"):
                candidate_urls.append(str(wj["output_url"]))
            for u in candidate_urls:
                _add_file(self._resolve_wan_output_path(u))

        if not files:
            raise ValueError("近 24 小时内暂无可打包的已完成产物")
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        zip_name = f"roop_batch_{ts}.zip"
        zip_path = os.path.join(self.outputs_dir, zip_name)
        used_arcnames: set = set()
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as zf:
            for fp in files:
                base = os.path.basename(fp)
                arcname = base
                if arcname in used_arcnames:
                    stem, ext = os.path.splitext(base)
                    n = 2
                    while f"{stem}_{n}{ext}" in used_arcnames:
                        n += 1
                    arcname = f"{stem}_{n}{ext}"
                used_arcnames.add(arcname)
                zf.write(fp, arcname=arcname)
        self.asset_db.register_file(zip_path, "outputs", self.outputs_dir)
        return {
            "ok": True,
            "count": len(files),
            "name": zip_name,
            "download_url": build_file_url("outputs", zip_name, download=True),
        }

    # -- Wan Studio Bridge (Proxy helpers, queue merge, cross-tab transfer) --

    def fetch_wan_jobs(self, timeout: float = 1.2) -> List[Dict]:
        if not self.wan_url:
            return []
        now = time.monotonic()
        if now < self._wan_offline_until:
            return []
        try:
            req = urllib.request.Request(f"{self.wan_url}/api/wan/jobs", method="GET")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="ignore") or "{}")
            raw_jobs = data.get("jobs") or []
            out: List[Dict] = []
            for j in raw_jobs:
                status = str(j.get("status") or "pending")
                elapsed_raw = j.get("elapsed")
                if isinstance(elapsed_raw, (int, float)):
                    elapsed_str = f"{elapsed_raw:.1f}s"
                else:
                    elapsed_str = str(elapsed_raw or "-")
                dl_url = j.get("download_url") or j.get("output_url")
                if dl_url and "download=1" not in str(dl_url):
                    sep = "&" if "?" in str(dl_url) else "?"
                    dl_url = f"{dl_url}{sep}download=1"
                out.append({
                    "id": str(j.get("id") or ""),
                    "filename": str(j.get("filename") or j.get("id") or "Wan Task"),
                    "kind": str(j.get("kind") or "wan_i2v"),
                    "head_label": str(j.get("engine") or "Wan Studio"),
                    "engine": str(j.get("engine") or "Wan Studio"),
                    "source": "wan",
                    "status": status,
                    "pct": float(j.get("pct") or 0.0),
                    "progress": str(j.get("progress") or j.get("error") or ""),
                    "elapsed": elapsed_str,
                    "output_rel": None,
                    "output_url": j.get("output_url"),
                    "download_url": dl_url,
                    "outputs": j.get("outputs") or [],
                    "summary": str(j.get("summary") or ""),
                    "detail": j.get("detail") if isinstance(j.get("detail"), dict) else None,
                    "est_sec": j.get("est_sec"),
                    "eta_sec": j.get("eta_sec"),
                    "step_current": j.get("step_current"),
                    "step_total": j.get("step_total"),
                    "pass_current": j.get("pass_current"),
                    "pass_total": j.get("pass_total"),
                    "phase": str(j.get("phase") or ""),
                    "log_tail": str(j.get("error") or ""),
                    "created_at": float(j.get("created_at") or time.time()),
                    "finished_at": j.get("finished_at"),
                })
            return out
        except Exception:
            # Back off 5s when Wan backend is offline so 2s queue polling stays 0ms-fast
            self._wan_offline_until = now + 5.0
            return []

    def cancel_wan_job(self, job_id: str) -> Optional[str]:
        if not self.wan_url or not job_id:
            return None
        try:
            payload = json.dumps({"job_id": job_id}).encode("utf-8")
            req = urllib.request.Request(
                f"{self.wan_url}/api/wan/jobs/cancel",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=4.0) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="ignore") or "{}")
            return str(data.get("message") or f"已请求中止 Wan 任务 {job_id}")
        except Exception as exc:
            return f"取消 Wan 任务失败: {exc}"

    def import_wan_media(self, media_url: str, target_category: str = "inputs", filename: str = "") -> Dict:
        if not self.wan_url:
            raise ValueError("未配置 Wan 后端地址")
        if target_category not in ("inputs", "heads"):
            target_category = "inputs"
        if not media_url or not media_url.startswith("/api/wan/"):
            raise ValueError("无效的 Wan 媒体地址")
        full_url = f"{self.wan_url}{media_url}"
        req = urllib.request.Request(full_url, method="GET")
        with urllib.request.urlopen(req, timeout=60.0) as resp:
            raw_bytes = resp.read()
            if not filename:
                parsed = urllib.parse.urlsplit(media_url)
                filename = urllib.parse.unquote(os.path.basename(parsed.path)) or "wan_asset.png"
        return self.save_uploaded_stream(
            io.BytesIO(raw_bytes),
            content_length=len(raw_bytes),
            filename=filename,
            category=target_category,
            subfolder=".",
        )

    def push_asset_to_wan(self, category: str, rel_path: str) -> Dict:
        if not self.wan_url:
            raise ValueError("未配置 Wan 后端地址")
        fp = self.resolve_asset_path(category, rel_path)
        if not fp or not os.path.isfile(fp):
            raise ValueError("源资产文件不存在")
        fname = os.path.basename(fp)
        with open(fp, "rb") as f:
            raw_bytes = f.read()
        req = urllib.request.Request(
            f"{self.wan_url}/api/wan/upload",
            data=raw_bytes,
            headers={
                "Content-Type": "application/octet-stream",
                "X-Filename": urllib.parse.quote(fname),
                "Content-Length": str(len(raw_bytes)),
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60.0) as resp:
            return json.loads(resp.read().decode("utf-8", errors="ignore") or "{}")

    def queue_snapshot(self) -> Dict:
        now = time.time()
        with self._q_lock:
            vis = [
                j for j in self._jobs
                if j["finished_at"] is None or (now - j["finished_at"] <= self.RETENTION_SECONDS)
            ]
            running = [j for j in vis if j["status"] == "running"]
            pending = [j for j in vis if j["status"] == "pending"]
            finished = [j for j in vis if j["status"] not in ("running", "pending")]
            finished.sort(key=lambda x: x.get("finished_at") or 0, reverse=True)
            ordered = running + pending + finished

            jobs_out = []
            for j in ordered:
                out_rel = j.get("output_rel")
                out_url = j.get("output_url")
                dl_url = j.get("download_url")
                if j["status"] == "done" and not dl_url and os.path.isfile(j["output_fp"]) and is_within_dir(j["output_fp"], self.outputs_dir):
                    out_rel = os.path.relpath(j["output_fp"], self.outputs_dir).replace("\\", "/")
                    out_url = build_file_url("outputs", out_rel)
                    dl_url = build_file_url("outputs", out_rel, download=True)
                    j["output_rel"] = out_rel
                    j["output_url"] = out_url
                    j["download_url"] = dl_url
                jobs_out.append({
                    "id": j["id"],
                    "filename": j["filename"],
                    "kind": j["kind"],
                    "head_label": j["head_label"],
                    "engine": "Roop",
                    "source": "roop",
                    "status": j["status"],
                    "pct": j["pct"],
                    "progress": j["progress"],
                    "elapsed": j["elapsed"],
                    "output_rel": out_rel,
                    "output_url": out_url,
                    "download_url": dl_url,
                    "summary": j.get("summary") or "",
                    "detail": j.get("detail"),
                    "log_tail": j["log_tail"],
                    "created_at": j["created_at"],
                    "finished_at": j["finished_at"],
                })

        # Merge live Wan/Qwen/LoRA jobs when Wan backend is online
        wan_jobs = self.fetch_wan_jobs()
        if wan_jobs:
            all_jobs = jobs_out + wan_jobs
            r_all = [x for x in all_jobs if x["status"] == "running"]
            p_all = [x for x in all_jobs if x["status"] == "pending"]
            f_all = [x for x in all_jobs if x["status"] not in ("running", "pending")]
            f_all.sort(key=lambda x: x.get("finished_at") or x.get("created_at") or 0, reverse=True)
            jobs_out = r_all + p_all + f_all
            done_cnt = sum(1 for x in f_all if x["status"] == "done")
            return {
                "active_count": len(r_all) + len(p_all),
                "running_count": len(r_all),
                "pending_count": len(p_all),
                "done_count": done_cnt,
                "retention_hours": 24,
                "jobs": jobs_out,
            }

        done_cnt = sum(1 for j in finished if j["status"] == "done")
        return {
            "active_count": len(running) + len(pending),
            "running_count": len(running),
            "pending_count": len(pending),
            "done_count": done_cnt,
            "retention_hours": 24,
            "jobs": jobs_out,
        }


# ---------------------------------------------------------------------------
# HTTP Request Handler (Zero-dependency, Streaming Range + Binary Upload)
# ---------------------------------------------------------------------------

class StudioHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address, handler_cls, ctx: StudioContext):
        self.ctx = ctx
        super().__init__(server_address, handler_cls)


class StudioRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    @property
    def ctx(self) -> StudioContext:
        return self.server.ctx  # type: ignore[attr-defined]

    def log_message(self, format: str, *args) -> None:
        # Keep console clean: log errors or mutations, suppress noisy polling 200s
        try:
            msg = format % args
            if "/api/telemetry" in msg or "/api/queue" in msg and "GET " in msg:
                return
            sys.stdout.write(f"[HTTP] {self.address_string()} {msg}\n")
            sys.stdout.flush()
        except Exception:
            pass

    def _check_auth(self) -> bool:
        expected = self.ctx.auth_header
        if not expected:
            return True
        got = self.headers.get("Authorization")
        if got == expected:
            return True
        body = b"Authentication required"
        self.send_response(HTTPStatus.UNAUTHORIZED)
        self.send_header("WWW-Authenticate", 'Basic realm="Roop Studio"')
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        return False

    def _send_json(self, data: Dict, status: int = 200) -> None:
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_error_json(self, message: str, status: int = 400) -> None:
        self._send_json({"ok": False, "error": message}, status=status)

    def _read_json_body(self) -> Dict:
        length = int(self.headers.get("Content-Length") or "0")
        if length <= 0:
            return {}
        if length > 16 * 1024 * 1024:
            raise ValueError("JSON 请求体过大")
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def _serve_file_stream(
        self,
        abs_path: str,
        download: bool = False,
        cache_control: str = "no-cache",
        head_only: bool = False,
    ) -> None:
        if not os.path.isfile(abs_path):
            self._send_error_json("文件不存在", status=404)
            return

        file_size = os.path.getsize(abs_path)
        ctype, _ = mimetypes.guess_type(abs_path)
        if not ctype:
            ctype = "application/octet-stream"

        range_header = self.headers.get("Range")
        start = 0
        end = file_size - 1
        status = HTTPStatus.OK

        if range_header and range_header.startswith("bytes=") and file_size > 0:
            range_spec = range_header[6:].split(",")[0].strip()
            m = re.match(r"^(\d*)-(\d*)$", range_spec)
            if m:
                s_str, e_str = m.group(1), m.group(2)
                if s_str and e_str:
                    start, end = int(s_str), min(int(e_str), file_size - 1)
                elif s_str:
                    start = int(s_str)
                elif e_str:
                    suffix_len = int(e_str)
                    start = max(file_size - suffix_len, 0)
                if start >= file_size or start > end:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{file_size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                status = HTTPStatus.PARTIAL_CONTENT

        content_len = max(0, end - start + 1) if file_size > 0 else 0

        try:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(content_len))
            self.send_header("Cache-Control", "no-store" if download else cache_control)
            if status == HTTPStatus.PARTIAL_CONTENT:
                self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
            if download:
                fname = os.path.basename(abs_path)
                ascii_fallback = re.sub(r"[^\x20-\x7e]", "_", fname).replace('"', "_")
                utf8_name = urllib.parse.quote(fname)
                self.send_header(
                    "Content-Disposition",
                    f'attachment; filename="{ascii_fallback}"; filename*=UTF-8\'\'{utf8_name}',
                )
            self.end_headers()
            if head_only or content_len == 0:
                return

            with open(abs_path, "rb") as fp:
                fp.seek(start)
                remaining = content_len
                while remaining > 0:
                    chunk = fp.read(min(256 * 1024, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()
                    remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _proxy_wan(self, method: str, head_only: bool = False) -> None:
        """Transparent zero-dependency streaming reverse proxy for /api/wan/* -> WAN_BACKEND_URL."""
        wan_url = self.ctx.wan_url
        if not wan_url:
            self._send_json({"ok": False, "offline": True, "online": False, "error": "Wan Studio 后端未启用"}, status=200)
            return

        parsed_dst = urllib.parse.urlsplit(wan_url)
        host = parsed_dst.hostname or "127.0.0.1"
        port = parsed_dst.port or (443 if parsed_dst.scheme == "https" else 80)
        base_path = parsed_dst.path.rstrip("/")
        target_path = base_path + self.path

        fwd_headers = {"Connection": "close"}
        for h in ("Content-Type", "Content-Length", "Range", "X-Filename", "Accept", "If-None-Match", "If-Modified-Since"):
            val = self.headers.get(h)
            if val is not None:
                fwd_headers[h] = val

        body_bytes = None
        if method == "POST":
            clen = int(self.headers.get("Content-Length") or "0")
            if clen > 0:
                body_bytes = self.rfile.read(clen)

        is_health = self.path.startswith("/api/wan/health")
        timeout = 3.0 if is_health else 120.0
        conn = None
        try:
            if parsed_dst.scheme == "https":
                conn = http.client.HTTPSConnection(host, port, timeout=timeout)
            else:
                conn = http.client.HTTPConnection(host, port, timeout=timeout)
            conn.request(method, target_path, body=body_bytes, headers=fwd_headers)
            resp = conn.getresponse()

            self.ctx._wan_offline_until = 0.0
            self.send_response(resp.status)
            hop_by_hop = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers", "transfer-encoding", "upgrade"}
            has_clen = False
            for k, v in resp.getheaders():
                kl = k.lower()
                if kl in hop_by_hop:
                    continue
                if kl == "content-length":
                    has_clen = True
                self.send_header(k, v)
            if not has_clen:
                payload = resp.read() if not head_only else b""
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                if not head_only and payload:
                    self.wfile.write(payload)
                return

            self.end_headers()
            if head_only:
                return
            while True:
                chunk = resp.read(256 * 1024)
                if not chunk:
                    break
                self.wfile.write(chunk)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            self.ctx._wan_offline_until = time.monotonic() + 5.0
            if self.path.startswith("/api/wan/media/"):
                self._send_error_json("Wan 后端当前离线，无法读取媒体流", status=503)
            else:
                self._send_json(
                    {"ok": False, "offline": True, "online": False, "error": f"Wan Studio 后端离线 ({exc})"},
                    status=200,
                )
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    def _handle_get_or_head(self, head_only: bool = False) -> None:
        if not self._check_auth():
            return
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path.startswith("/api/wan/"):
            self._proxy_wan("HEAD" if head_only else "GET", head_only=head_only)
            return

        # Static entry & frontend assets
        if path in ("/", "/index.html"):
            self._serve_file_stream(
                os.path.join(STATIC_DIR, "index.html"),
                cache_control="no-cache",
                head_only=head_only,
            )
            return

        if path.startswith("/static/"):
            rel = urllib.parse.unquote(path[len("/static/"):]).lstrip("/")
            full = os.path.normpath(os.path.join(STATIC_DIR, rel))
            if not is_within_dir(full, STATIC_DIR) or not os.path.isfile(full):
                self._send_error_json("静态资源不存在", status=404)
                return
            self._serve_file_stream(full, cache_control="no-cache", head_only=head_only)
            return

        # Ephemeral batch zip downloads (from /tmp staging)
        if path.startswith("/api/temp-download/"):
            token = path[len("/api/temp-download/"):].strip("/")
            found = self.ctx.get_temp_download(token)
            if not found:
                self._send_error_json("临时下载包已过期或不存在，请重新打包", status=404)
                return
            zip_fp, _zip_name = found
            self._serve_file_stream(
                zip_fp,
                download=True,
                cache_control="no-store",
                head_only=head_only,
            )
            return

        # Media & download stream with HTTP Range support
        if path.startswith("/api/files/"):
            rest = path[len("/api/files/"):]
            parts = rest.split("/", 1)
            if len(parts) != 2:
                self._send_error_json("无效的文件路径", status=400)
                return
            cat, enc_rel = parts[0], parts[1]
            rel = urllib.parse.unquote(enc_rel)
            full = self.ctx.resolve_asset_path(cat, rel)
            if not full or not os.path.isfile(full):
                self._send_error_json("文件不存在", status=404)
                return

            want_thumb = qs.get("thumb", ["0"])[0] == "1"
            want_dl = qs.get("download", ["0"])[0] == "1"
            if want_thumb and Path(full).suffix.lower() in IMAGE_EXTS:
                thumb_bytes = self.ctx.get_thumbnail_bytes(full)
                if thumb_bytes is not None:
                    try:
                        self.send_response(HTTPStatus.OK)
                        self.send_header("Content-Type", "image/jpeg")
                        self.send_header("Content-Length", str(len(thumb_bytes)))
                        self.send_header("Cache-Control", "public, max-age=300")
                        self.end_headers()
                        if not head_only:
                            self.wfile.write(thumb_bytes)
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    return

            self._serve_file_stream(
                full,
                download=want_dl,
                cache_control="public, max-age=60" if not want_dl else "no-store",
                head_only=head_only,
            )
            return

        if head_only:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return

        # JSON APIs
        if path == "/api/status":
            self._send_json(self.ctx.status_payload())
            return

        if path == "/api/telemetry":
            snap = self.ctx.telemetry.snapshot(self.ctx.provider, self.ctx.video_encoder)
            snap["auto_stop"] = self.ctx.get_auto_stop_info()
            self._send_json(snap)
            return

        if path == "/api/heads":
            self._send_json({"heads": self.ctx.list_heads()})
            return

        if path == "/api/queue":
            self._send_json(self.ctx.queue_snapshot())
            return

        if path == "/api/assets":
            cat = qs.get("category", ["outputs"])[0]
            if cat not in self.ctx.category_dirs:
                self._send_error_json("无效的分类", status=400)
                return
            folder = qs.get("folder", ["all"])[0]
            q = qs.get("q", [""])[0]
            items = self.ctx.scan_assets(cat, folder=folder, query=q)
            folders = self.ctx.list_subfolders(cat)
            total_bytes = sum(it["size_bytes"] for it in items)
            self._send_json({
                "category": cat,
                "folder": folder,
                "folders": folders,
                "count": len(items),
                "total_bytes": total_bytes,
                "total_mb": round(total_bytes / (1024 * 1024), 2),
                "items": items,
            })
            return

        self._send_error_json("接口不存在", status=404)

    def do_HEAD(self) -> None:
        self._handle_get_or_head(head_only=True)

    def do_GET(self) -> None:
        self._handle_get_or_head(head_only=False)

    def do_POST(self) -> None:
        if not self._check_auth():
            return
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        try:
            if path.startswith("/api/wan/"):
                self._proxy_wan("POST", head_only=False)
                return

            # Binary streaming upload
            if path == "/api/upload":
                content_length = int(self.headers.get("Content-Length") or "0")
                if content_length <= 0:
                    self._send_error_json("请求体为空，缺少 Content-Length", status=400)
                    return
                raw_fname = qs.get("filename", [""])[0] or self.headers.get("X-Filename", "")
                filename = urllib.parse.unquote(raw_fname) if raw_fname else "upload.bin"
                category = qs.get("category", ["inputs"])[0]
                subfolder = qs.get("subfolder", ["."])[0]
                res = self.ctx.save_uploaded_stream(
                    self.rfile,
                    content_length=content_length,
                    filename=filename,
                    category=category,
                    subfolder=subfolder,
                )
                self._send_json(res)
                return

            body = self._read_json_body()

            if path == "/api/check-hashes":
                items = body.get("items") or []
                cats = body.get("categories")
                results = self.ctx.check_hashes(items, categories=cats)
                self._send_json({"ok": True, "results": results})
                return

            if path == "/api/heads/save":
                saved = self.ctx.save_head_copy(
                    category=str(body.get("category") or "heads"),
                    rel_path=str(body.get("rel_path") or ""),
                    character_name=str(body.get("name") or ""),
                )
                self._send_json({"ok": True, "head": saved, "heads": self.ctx.list_heads()})
                return

            if path == "/api/heads/save-norm":
                saved = self.ctx.save_norm_head(
                    source_refs=list(body.get("sources") or []),
                    name=str(body.get("name") or ""),
                )
                self._send_json({"ok": True, "head": saved, "heads": self.ctx.list_heads()})
                return

            if path == "/api/queue/enqueue":
                res = self.ctx.enqueue_jobs(body)
                self._send_json({"ok": True, **res})
                return

            if path == "/api/queue/cancel":
                msg = self.ctx.cancel_job(str(body.get("job_id") or ""))
                self._send_json({"ok": True, "message": msg, "queue": self.ctx.queue_snapshot()})
                return

            if path == "/api/queue/move":
                ok = self.ctx.move_job(str(body.get("job_id") or ""), str(body.get("direction") or "up"))
                self._send_json({"ok": ok, "queue": self.ctx.queue_snapshot()})
                return

            if path == "/api/queue/reorder":
                ok = self.ctx.reorder_job(str(body.get("src_id") or ""), str(body.get("dst_id") or ""))
                self._send_json({"ok": ok, "queue": self.ctx.queue_snapshot()})
                return

            if path == "/api/queue/cancel-pending":
                cnt = self.ctx.cancel_all_pending()
                self._send_json({"ok": True, "cancelled": cnt, "queue": self.ctx.queue_snapshot()})
                return

            if path == "/api/queue/clear-finished":
                cnt = self.ctx.clear_finished()
                self._send_json({"ok": True, "cleared": cnt, "queue": self.ctx.queue_snapshot()})
                return

            if path == "/api/queue/pack-zip":
                res = self.ctx.pack_completed_zip()
                self._send_json(res)
                return

            if path == "/api/assets/folder":
                folder = self.ctx.create_folder(str(body.get("category") or "outputs"), str(body.get("name") or ""))
                self._send_json({"ok": True, "folder": folder})
                return

            if path == "/api/assets/move":
                moved = self.ctx.move_assets(
                    category=str(body.get("category") or "outputs"),
                    rel_paths=list(body.get("rel_paths") or []),
                    dest_folder=str(body.get("dest_folder") or "."),
                )
                self._send_json({"ok": True, "moved": moved})
                return

            if path == "/api/assets/rename":
                new_rel = self.ctx.rename_asset(
                    category=str(body.get("category") or "outputs"),
                    rel_path=str(body.get("rel_path") or ""),
                    new_name=str(body.get("new_name") or ""),
                )
                self._send_json({"ok": True, "rel_path": new_rel})
                return

            if path == "/api/assets/delete":
                deleted = self.ctx.delete_assets(
                    category=str(body.get("category") or "outputs"),
                    rel_paths=list(body.get("rel_paths") or []),
                )
                self._send_json({"ok": True, "deleted": deleted})
                return

            if path == "/api/assets/pack-zip":
                res = self.ctx.pack_assets_zip(
                    category=str(body.get("category") or "outputs"),
                    rel_paths=list(body.get("rel_paths") or []),
                )
                self._send_json(res)
                return

            if path == "/api/auto-stop":
                info = self.ctx.update_auto_stop(body)
                self._send_json({"ok": True, "auto_stop": info})
                return

            if path == "/api/wan-bridge/import":
                res = self.ctx.import_wan_media(
                    media_url=str(body.get("media_url") or ""),
                    target_category=str(body.get("category") or "inputs"),
                    filename=str(body.get("filename") or ""),
                )
                self._send_json(res)
                return

            if path == "/api/wan-bridge/push":
                res = self.ctx.push_asset_to_wan(
                    category=str(body.get("category") or "outputs"),
                    rel_path=str(body.get("rel_path") or ""),
                )
                self._send_json(res)
                return

            self._send_error_json("接口不存在", status=404)
        except ValueError as exc:
            self._send_error_json(str(exc), status=400)
        except json.JSONDecodeError:
            self._send_error_json("无效的 JSON 请求体", status=400)
        except Exception as exc:
            self._send_error_json(f"服务器内部错误: {exc}", status=500)


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Launch Roop Studio Modern Web Server")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=6006, help="Server port (default: 6006)")
    parser.add_argument("--provider", type=str, default=None, help="Execution provider: cuda or cpu")
    parser.add_argument("--threads", type=int, default=4, help="Default execution threads (default: 4)")
    parser.add_argument("--data-dir", type=str, default=None, help="Optional custom data root for heads/inputs/outputs")
    parser.add_argument("--auth", type=str, default=None, help="Optional Basic Auth in 'user:password' format")
    parser.add_argument("--wan-url", type=str, default=None, help="Optional Wan Studio backend URL (default: env WAN_BACKEND_URL or http://127.0.0.1:7860)")
    return parser.parse_args()


def main():
    args = parse_args()
    auth_header = None
    if args.auth and ":" in args.auth:
        token = base64.b64encode(args.auth.encode("utf-8")).decode("ascii")
        auth_header = f"Basic {token}"

    ctx = StudioContext(
        data_dir=args.data_dir,
        provider=args.provider,
        threads=args.threads,
        auth_header=auth_header,
        wan_url=args.wan_url,
    )
    server = StudioHTTPServer((args.host, args.port), StudioRequestHandler, ctx)
    print(
        f"[ROOP STUDIO] Running on http://{args.host}:{args.port} "
        f"(provider={ctx.provider}, encoder={ctx.video_encoder}, threads={ctx.default_threads}, "
        f"data_dir={ctx.data_dir})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[ROOP STUDIO] Shutting down...", flush=True)
    finally:
        server.server_close()
        shutil.rmtree(ctx.staging_root, ignore_errors=True)


if __name__ == "__main__":
    main()
