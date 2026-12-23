import argparse
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import gradio as gr
import onnxruntime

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
body, .gradio-container {
    background: #f4f6fb !important;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Inter", "PingFang SC", sans-serif !important;
}
.gradio-container {
    max-width: 1280px !important;
    margin: 0 auto !important;
    padding: 18px 24px 36px !important;
}

/* Compact top studio header */
.studio-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 12px;
    background: linear-gradient(120deg, #0f172a 0%, #1e293b 60%, #312e81 100%);
    border-radius: 14px;
    padding: 16px 22px;
    color: #f8fafc;
    box-shadow: 0 6px 20px rgba(15, 23, 42, 0.14);
}
.studio-title-wrap h1 {
    margin: 0 !important;
    font-size: 1.25rem !important;
    font-weight: 700 !important;
    color: #ffffff !important;
    letter-spacing: -0.01em;
}
.studio-title-wrap p {
    margin: 3px 0 0 0 !important;
    font-size: 0.84rem !important;
    color: #94a3b8 !important;
}
.studio-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
}
.studio-pill {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    background: rgba(255, 255, 255, 0.10);
    color: #e2e8f0;
    border: 1px solid rgba(255, 255, 255, 0.14);
}
.studio-pill.gpu {
    background: rgba(16, 185, 129, 0.20);
    color: #6ee7b7;
    border-color: rgba(16, 185, 129, 0.35);
}

/* Clean white cards with subtle shadow */
.panel-card {
    background: #ffffff !important;
    border: 1px solid #e2e8f0 !important;
    border-radius: 14px !important;
    padding: 18px !important;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04) !important;
}
.section-label {
    font-size: 0.9rem !important;
    font-weight: 650 !important;
    color: #1e293b !important;
    margin: 0 0 8px 0 !important;
}

/* Align rows with inputs + buttons cleanly at the bottom */
.align-end {
    align-items: flex-end !important;
    gap: 10px !important;
}
.align-center {
    align-items: center !important;
    gap: 16px !important;
}

/* Strip clunky classic Gradio blue/grey label fills cleanly without breaking accordions */
.panel-card .block:not(.accordion) {
    border: none !important;
    box-shadow: none !important;
    background: transparent !important;
}
.panel-card .accordion {
    border: 1px solid #e2e8f0 !important;
    border-radius: 10px !important;
    background: #f8fafc !important;
    box-shadow: none !important;
    overflow: hidden !important;
}
.panel-card span[data-testid="block-info"],
.panel-card .block > label > span {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 0 4px 0 !important;
    font-weight: 600 !important;
    font-size: 0.82rem !important;
    color: #475569 !important;
}
.panel-card input[type="text"],
.panel-card input[type="number"],
.panel-card textarea,
.panel-card select,
.panel-card .wrap-inner {
    border-radius: 10px !important;
    border-color: #cbd5e1 !important;
    background: #f8fafc !important;
}

/* Clean tab bar */
.tabs > .tab-nav {
    border-bottom: 1px solid #e2e8f0 !important;
    margin-bottom: 14px !important;
    gap: 6px !important;
}
.tabs > .tab-nav button {
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    padding: 8px 16px !important;
    border-radius: 10px 10px 0 0 !important;
}

.asset-checkboxes .wrap {
    max-height: 220px;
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
DEFAULT_THREADS = 8 if EXECUTION_PROVIDER == "cuda" else 4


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


def render_header_html() -> str:
    n_heads = len(scan_assets(HEADS_DIR))
    n_inputs = len(scan_assets(INPUTS_DIR))
    n_outputs = len(scan_assets(OUTPUTS_DIR))
    gpu_class = "gpu" if EXECUTION_PROVIDER == "cuda" else ""
    gpu_label = "GPU · CUDA" if EXECUTION_PROVIDER == "cuda" else "CPU"
    return f"""
    <div class="studio-header">
      <div class="studio-title-wrap">
        <h1>Roop AIGC Studio</h1>
        <p>AI 人物动作克隆 · 实时逐帧进度 · 云端资产管理</p>
      </div>
      <div class="studio-pills">
        <span class="studio-pill {gpu_class}">⚡ {gpu_label}</span>
        <span class="studio-pill">👤 人物 {n_heads}</span>
        <span class="studio-pill">🎞️ 素材 {n_inputs}</span>
        <span class="studio-pill">🎬 产物 {n_outputs}</span>
      </div>
    </div>
    """


# ---------------------------------------------------------------------------
# Roop Subprocess Runner with Real-Time Stage + Frame Progress
# ---------------------------------------------------------------------------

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
):
    processors = ["face_swapper", "face_enhancer"] if use_enhancer else ["face_swapper"]
    cmd = [
        sys.executable,
        "-u",
        "run.py",
        "--execution-provider", EXECUTION_PROVIDER,
        "-s", head_image_fp,
        "-t", target_fp,
        "-o", output_fp,
        "--similar-face-distance", str(face_sim_dist),
        "--execution-threads", str(int(threads)),
        "--frame-processor", *processors,
    ]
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

    emit(0.02, f"步骤 1/{total_steps}: 校验人脸并准备处理...", force=True)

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

            if "Extracting frames" in line:
                stage = "extract"
                emit(0.05, f"步骤 1/{total_steps}: 正在抽帧 (ffmpeg)...", force=True)
            elif "[ROOP.FACE-SWAPPER] Progressing" in line:
                stage = "swap"
                emit(swap_range[0], f"步骤 2/{total_steps}: 正在逐帧换脸...", force=True)
            elif "[ROOP.FACE-ENHANCER] Progressing" in line:
                stage = "enhance"
                emit(enh_range[0], f"步骤 3/{total_steps}: 正在逐帧面部增强 (GFPGAN)...", force=True)
            elif "Creating video" in line:
                stage = "encode"
                step_idx = 4 if use_enhancer else 3
                emit(0.92 if use_enhancer else 0.90, f"步骤 {step_idx}/{total_steps}: 正在合成视频 (ffmpeg)...", force=True)
            elif "Restoring audio" in line or "Skipping audio" in line:
                stage = "audio"
                emit(0.97, f"步骤 {total_steps}/{total_steps}: 正在合并音轨...", force=True)
            elif "Cleaning temporary resources" in line:
                stage = "clean"
                emit(0.99, f"步骤 {total_steps}/{total_steps}: 正在清理临时文件...", force=True)
            elif line.startswith("Processing:") and stage in ("swap", "enhance"):
                m = TQDM_RE.search(line)
                if m:
                    cur, tot = int(m.group(1)), max(int(m.group(2)), 1)
                    ratio = cur / tot
                    timing = m.group(3).strip()
                    rate = (m.group(4) or "").strip()
                    rate_str = f" · {rate}" if rate else ""
                    if stage == "swap":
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
# Character & Inference Handlers
# ---------------------------------------------------------------------------

def save_head_to_library(head_image_fp, character_name):
    if not head_image_fp or not os.path.isfile(head_image_fp):
        gr.Warning("请先上传一张人物头像图片")
        return gr.update(choices=list_head_choices()), "", render_header_html()
    ext = Path(head_image_fp).suffix.lower() or ".png"
    safe_name = sanitize_name(character_name or Path(head_image_fp).stem, fallback="character")
    dst = os.path.join(HEADS_DIR, f"{safe_name}{ext}")
    shutil.copy2(head_image_fp, dst)
    gr.Info(f"已保存到人物库：{os.path.basename(dst)}")
    return gr.update(choices=list_head_choices(), value=dst), "", render_header_html()


def on_dropdown_select(selected_path):
    return gr.update(choices=list_head_choices()), selected_path


def refresh_heads():
    choices = list_head_choices()
    gr.Info(f"已刷新人物库（共 {len(choices)} 个）")
    return gr.update(choices=choices), gr.update(choices=list_subfolders(OUTPUTS_DIR)), render_header_html()


def process_image(
    head_image_fp,
    target_image_fp,
    output_folder,
    auto_archive_input,
    use_enhancer,
    use_many_faces,
    face_sim_dist,
    threads,
    progress=gr.Progress(),
):
    if not head_image_fp:
        raise gr.Error("请先上传或选择一个 AI 人物头像")
    if not target_image_fp:
        raise gr.Error("请先上传目标图片")

    if auto_archive_input:
        archive_uploaded_input(target_image_fp)

    out_dir = resolve_output_dir(output_folder)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    head_stem = Path(head_image_fp).stem
    target_stem = Path(target_image_fp).stem
    output_fp = os.path.join(out_dir, f"{head_stem}_{target_stem}_{ts}_swap.jpeg")

    cmd = build_roop_cmd(
        head_image_fp=head_image_fp,
        target_fp=target_image_fp,
        output_fp=output_fp,
        use_enhancer=use_enhancer,
        face_sim_dist=face_sim_dist,
        threads=threads,
        use_many_faces=use_many_faces,
        keep_fps=False,
    )
    code, log_text = run_roop(
        cmd,
        use_enhancer=use_enhancer,
        progress_cb=lambda frac, desc: progress(frac, desc=desc),
    )
    if code != 0 or not os.path.isfile(output_fp):
        raise gr.Error(f"图片处理失败 (exit={code})，请查看日志")
    gr.Info("图片换脸完成！")
    return output_fp, f"完成: {os.path.relpath(output_fp, OUTPUTS_DIR)}\n\n{log_text[-1500:]}", render_header_html()


def process_video(
    head_image_fp,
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
    if not head_image_fp:
        raise gr.Error("请先上传或选择一个 AI 人物头像")
    if not target_video_fp:
        raise gr.Error("请先上传目标视频")

    if auto_archive_input:
        archive_uploaded_input(target_video_fp)

    out_dir = resolve_output_dir(output_folder)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    head_stem = Path(head_image_fp).stem
    target_stem = Path(target_video_fp).stem
    output_fp = os.path.join(out_dir, f"{head_stem}_{target_stem}_{ts}_swap.mp4")

    cmd = build_roop_cmd(
        head_image_fp=head_image_fp,
        target_fp=target_video_fp,
        output_fp=output_fp,
        use_enhancer=use_enhancer,
        face_sim_dist=face_sim_dist,
        threads=threads,
        skip_nonswap_frame=skip_nonswap_frame,
        use_many_faces=use_many_faces,
        keep_fps=keep_fps,
    )
    code, log_text = run_roop(
        cmd,
        use_enhancer=use_enhancer,
        progress_cb=lambda frac, desc: progress(frac, desc=desc),
    )
    if code != 0 or not os.path.isfile(output_fp):
        raise gr.Error(f"视频处理失败 (exit={code})，请查看日志")
    gr.Info("视频换脸完成！")
    return output_fp, f"完成: {os.path.relpath(output_fp, OUTPUTS_DIR)}\n\n{log_text[-2000:]}", render_header_html()


def process_batch_videos(
    head_image_fp,
    target_video_files,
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
    if not head_image_fp:
        raise gr.Error("请先上传或选择一个 AI 人物头像")
    if not target_video_files:
        raise gr.Error("请至少上传一个目标视频")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    head_stem = Path(head_image_fp).stem
    base_out = resolve_output_dir(output_folder)
    batch_dir = os.path.join(base_out, f"batch_{head_stem}_{ts}")
    os.makedirs(batch_dir, exist_ok=True)

    video_paths = [f if isinstance(f, str) else f.name for f in target_video_files]
    total = len(video_paths)
    succeeded_files = []
    logs = [f"开始批量处理：共 {total} 个视频，人物={os.path.basename(head_image_fp)}，目录={os.path.relpath(batch_dir, OUTPUTS_DIR)}"]

    for idx, vpath in enumerate(video_paths, start=1):
        if auto_archive_input:
            archive_uploaded_input(vpath)
        vname = os.path.basename(vpath)
        target_stem = Path(vpath).stem
        output_fp = os.path.join(batch_dir, f"{head_stem}_{target_stem}_swap.mp4")

        cmd = build_roop_cmd(
            head_image_fp=head_image_fp,
            target_fp=vpath,
            output_fp=output_fp,
            use_enhancer=use_enhancer,
            face_sim_dist=face_sim_dist,
            threads=threads,
            skip_nonswap_frame=skip_nonswap_frame,
            use_many_faces=use_many_faces,
            keep_fps=keep_fps,
        )

        def make_cb(i=idx, name=vname):
            base = (i - 1) / total
            span = 1.0 / total
            return lambda frac, desc: progress(base + span * frac, desc=f"[视频 {i}/{total}: {name}] {desc}")

        code, log_text = run_roop(cmd, use_enhancer=use_enhancer, progress_cb=make_cb())
        if code == 0 and os.path.isfile(output_fp):
            succeeded_files.append(output_fp)
            logs.append(f"[OK {idx}/{total}] {vname} -> {os.path.basename(output_fp)}")
        else:
            tail = log_text.splitlines()[-5:] if log_text else []
            logs.append(f"[FAIL {idx}/{total}] {vname} (exit={code}) {' | '.join(tail)}")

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

    return zip_path, succeeded_files, "\n".join(logs), render_header_html()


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
        render_header_html(),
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


def send_asset_to_workspace(category: str, rel_path: Optional[str]):
    if not rel_path:
        gr.Warning("请先选择要载入的文件")
        return gr.update(), gr.update(), gr.update()
    base_dir = CATEGORY_DIRS.get(category, OUTPUTS_DIR)
    full_path = os.path.join(base_dir, rel_path)
    if not is_within_dir(full_path, base_dir) or not os.path.isfile(full_path):
        gr.Warning("文件不存在")
        return gr.update(), gr.update(), gr.update()
    ext = Path(full_path).suffix.lower()
    if category == "AI 人物库 (heads)" and ext in IMAGE_EXTS:
        gr.Info(f"已切换当前 AI 人物头像：{os.path.basename(full_path)}")
        return full_path, gr.update(), gr.update()
    if ext in VIDEO_EXTS:
        gr.Info(f"已载入到「视频换脸」目标视频：{os.path.basename(full_path)}")
        return gr.update(), gr.update(), full_path
    if ext in IMAGE_EXTS:
        gr.Info(f"已载入到「图片换脸」目标图片：{os.path.basename(full_path)}")
        return gr.update(), full_path, gr.update()
    gr.Warning("该文件类型不支持直接载入")
    return gr.update(), gr.update(), gr.update()


# ---------------------------------------------------------------------------
# UI Layout
# ---------------------------------------------------------------------------

def build_demo():
    init_heads = list_head_choices()
    default_head_val = init_heads[0][1] if init_heads else None

    with gr.Blocks(title="Roop AIGC Studio") as demo:
        hero_html = gr.HTML(render_header_html())

        # 顶部公共工作栏：干净白卡，左人物头像 + 右参数配置，杜绝错位灰块
        with gr.Column(elem_classes=["panel-card"]):
            with gr.Row(equal_height=False):
                # 左侧：人物头像预览与上传
                with gr.Column(scale=1, min_width=240):
                    gr.Markdown("#### AI 人物头像", elem_classes=["section-label"])
                    head_image_fp = gr.Image(
                        value=default_head_val,
                        show_label=False,
                        type="filepath",
                        height=210,
                    )

                # 右侧：人物库切换 + 保存 + 常用参数 + 折叠高级参数
                with gr.Column(scale=3, min_width=420):
                    with gr.Row(elem_classes=["align-end"]):
                        dropdown = gr.Dropdown(
                            choices=init_heads,
                            value=default_head_val,
                            label="人物库 (heads/)",
                            interactive=True,
                            scale=4,
                        )
                        btn_refresh_head = gr.Button("🔄 刷新", variant="secondary", scale=1, min_width=88)

                    with gr.Row(elem_classes=["align-end"]):
                        character_name = gr.Textbox(
                            label="保存为新人物",
                            placeholder="如 hero_v1",
                            scale=3,
                        )
                        btn_save_head = gr.Button("💾 保存", variant="secondary", scale=1, min_width=88)
                        output_folder_dropdown = gr.Dropdown(
                            choices=list_subfolders(OUTPUTS_DIR),
                            value=".",
                            allow_custom_value=True,
                            label="输出目录（可手输新建）",
                            scale=3,
                        )

                    with gr.Row(elem_classes=["align-center"]):
                        enhancer_checkbox = gr.Checkbox(value=False, label="GFPGAN 面部增强", container=False)
                        use_many_faces = gr.Checkbox(value=True, label="大动作/多人 (many-faces)", container=False)
                        keep_fps_checkbox = gr.Checkbox(value=True, label="保持原帧率 (keep-fps)", container=False)

                    with gr.Accordion("⚙️ 高级参数", open=False):
                        with gr.Row(elem_classes=["align-center"]):
                            skip_nonswap_checkbox = gr.Checkbox(value=False, label="剔除未替换帧 (skip_nonswap_frame)", container=False)
                            auto_archive_checkbox = gr.Checkbox(value=True, label="上传素材自动归档到 inputs/", container=False)
                        with gr.Row():
                            face_sim_dist = gr.Number(value=DEFAULT_FACE_SIM_DIST, label="FACE_SIM_DIST（单人推荐 0.95）")
                            threads_slider = gr.Slider(
                                minimum=1,
                                maximum=24,
                                step=1,
                                value=DEFAULT_THREADS,
                                label="执行线程数（T4 推荐 8，A100 推荐 16）",
                            )

        # 主功能区：4 个结构对称、职责单一的 Tab
        with gr.Tabs():
            # Tab 1: 视频换脸（左右完全对称）
            with gr.Tab("🎬 视频换脸"):
                with gr.Row(equal_height=True):
                    with gr.Column(scale=1, elem_classes=["panel-card"]):
                        gr.Markdown("#### 上传白模 / 目标动作视频", elem_classes=["section-label"])
                        target_video = gr.Video(label="目标视频", height=320)
                        btn_video = gr.Button("🚀 开始视频换脸", variant="primary", size="lg")

                    with gr.Column(scale=1, elem_classes=["panel-card"]):
                        gr.Markdown("#### 换脸结果", elem_classes=["section-label"])
                        output_video = gr.Video(label="结果视频", height=320)
                        with gr.Accordion("📋 运行日志", open=False):
                            video_log = gr.Textbox(label="输出详情", lines=8, interactive=False)

            # Tab 2: 批量视频换脸
            with gr.Tab("📦 批量视频换脸"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=1, elem_classes=["panel-card"]):
                        gr.Markdown("#### 批量上传动作视频（同一人物）", elem_classes=["section-label"])
                        batch_videos_input = gr.File(
                            label="可一次多选多个 mp4 / mov / mkv 视频",
                            file_count="multiple",
                            file_types=["video"],
                        )
                        btn_batch = gr.Button("🚀 开始批量处理（实时进度）", variant="primary", size="lg")

                    with gr.Column(scale=1, elem_classes=["panel-card"]):
                        gr.Markdown("#### 批量产出下载", elem_classes=["section-label"])
                        batch_zip_output = gr.File(label="一键下载全部结果 (.zip)")
                        batch_files_output = gr.Files(label="单个结果视频列表")
                with gr.Accordion("📋 批量处理日志", open=False):
                    batch_log = gr.Textbox(label="日志详情", lines=8, interactive=False)

            # Tab 3: 单图换脸（左右完全对称）
            with gr.Tab("🖼️ 图片换脸"):
                with gr.Row(equal_height=True):
                    with gr.Column(scale=1, elem_classes=["panel-card"]):
                        gr.Markdown("#### 上传目标图片", elem_classes=["section-label"])
                        target_image_fp = gr.Image(label="目标图片", type="filepath", height=320)
                        btn_image = gr.Button("🖼️ 开始图片换脸", variant="primary", size="lg")

                    with gr.Column(scale=1, elem_classes=["panel-card"]):
                        gr.Markdown("#### 换脸结果", elem_classes=["section-label"])
                        output_image = gr.Image(label="结果图片", type="filepath", height=320)
                        with gr.Accordion("📋 运行日志", open=False):
                            image_log = gr.Textbox(label="输出详情", lines=6, interactive=False)

            # Tab 4: 资产库管理
            with gr.Tab("🗂️ 资产库"):
                with gr.Column(elem_classes=["panel-card"]):
                    with gr.Row(elem_classes=["align-end"]):
                        asset_category = gr.Radio(
                            choices=list(CATEGORY_DIRS.keys()),
                            value="生成产物 (outputs)",
                            label="资产分类",
                            scale=3,
                        )
                        asset_folder_filter = gr.Dropdown(
                            choices=["全部"] + list_subfolders(OUTPUTS_DIR),
                            value="全部",
                            label="筛选文件夹",
                            scale=2,
                        )
                        new_folder_input = gr.Textbox(
                            label="新建文件夹",
                            placeholder="如: 武打CG / 练功",
                            scale=2,
                        )
                        btn_create_folder = gr.Button("➕ 新建", variant="secondary", scale=1, min_width=88)
                        btn_asset_refresh = gr.Button("🔄 刷新", variant="secondary", scale=1, min_width=88)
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
                            label="勾选要批量操作的文件",
                            elem_classes=["asset-checkboxes"],
                        )
                        with gr.Row(elem_classes=["align-end"]):
                            move_dest_folder = gr.Dropdown(
                                choices=list_subfolders(OUTPUTS_DIR),
                                value=".",
                                label="归档目标文件夹",
                                scale=2,
                            )
                            btn_move_assets = gr.Button("📁 移动选中", variant="secondary", scale=1)
                            btn_delete_assets = gr.Button("🗑️ 删除选中", variant="stop", scale=1)
                        with gr.Row(elem_classes=["align-end"]):
                            rename_input = gr.Textbox(
                                label="重命名（仅勾选 1 个文件时生效）",
                                placeholder="输入新文件名",
                                scale=3,
                            )
                            btn_rename_asset = gr.Button("✏️ 重命名", variant="secondary", scale=1)

                    with gr.Column(scale=2, elem_classes=["panel-card"]):
                        gr.Markdown("#### 预览与复用", elem_classes=["section-label"])
                        preview_selector = gr.Dropdown(choices=[], label="当前选中文件", interactive=True)
                        preview_info = gr.Markdown("请选择文件预览")
                        preview_video = gr.Video(label="视频预览", height=280, visible=False)
                        preview_image = gr.Image(label="图片预览", type="filepath", height=280, visible=False)
                        preview_download = gr.File(label="下载原文件")
                        btn_send_to_work = gr.Button("⚡ 载入到工作区（设为人物或目标素材）", variant="primary")

        # -------------------------------------------------------------------
        # Event Bindings
        # -------------------------------------------------------------------
        dropdown.change(on_dropdown_select, inputs=[dropdown], outputs=[dropdown, head_image_fp])
        btn_save_head.click(
            save_head_to_library,
            inputs=[head_image_fp, character_name],
            outputs=[dropdown, character_name, hero_html],
        )
        btn_refresh_head.click(
            refresh_heads,
            outputs=[dropdown, output_folder_dropdown, hero_html],
        )

        btn_video.click(
            process_video,
            inputs=[
                head_image_fp,
                target_video,
                output_folder_dropdown,
                auto_archive_checkbox,
                enhancer_checkbox,
                skip_nonswap_checkbox,
                use_many_faces,
                keep_fps_checkbox,
                face_sim_dist,
                threads_slider,
            ],
            outputs=[output_video, video_log, hero_html],
        )
        btn_batch.click(
            process_batch_videos,
            inputs=[
                head_image_fp,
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
            outputs=[batch_zip_output, batch_files_output, batch_log, hero_html],
        )
        btn_image.click(
            process_image,
            inputs=[
                head_image_fp,
                target_image_fp,
                output_folder_dropdown,
                auto_archive_checkbox,
                enhancer_checkbox,
                use_many_faces,
                face_sim_dist,
                threads_slider,
            ],
            outputs=[output_image, image_log, hero_html],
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
            hero_html,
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
            outputs=[head_image_fp, target_image_fp, target_video],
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
        spacing_size="md",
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
