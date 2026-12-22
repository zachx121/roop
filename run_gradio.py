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

BASE_DIR = os.path.abspath(".")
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

DEFAULT_FACE_SIM_DIST = 0.95  # default 0.85, 单人视频时调大让替换更稳定，避免某些帧没替换到
TQDM_RE = re.compile(r"(\d+)/(\d+)\s+\[([^,\]]+)(?:,\s*([^,\]]+))?")

CUSTOM_CSS = """
.gradio-container {
    max-width: 1380px !important;
    margin: 0 auto !important;
}
.studio-hero {
    background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 55%, #312e81 100%);
    border-radius: 16px;
    padding: 20px 26px;
    color: #f8fafc !important;
    margin-bottom: 14px;
    box-shadow: 0 10px 28px rgba(15, 23, 42, 0.22);
    border: 1px solid rgba(129, 140, 248, 0.25);
}
.studio-hero h1 {
    margin: 0 0 6px 0 !important;
    font-size: 1.55rem !important;
    font-weight: 700 !important;
    letter-spacing: -0.02em;
    color: #ffffff !important;
}
.studio-hero p {
    margin: 0 !important;
    color: #cbd5e1 !important;
    font-size: 0.92rem !important;
}
.studio-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 12px;
}
.studio-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 11px;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
    background: rgba(255, 255, 255, 0.11);
    color: #e2e8f0;
    border: 1px solid rgba(255, 255, 255, 0.14);
}
.studio-pill.gpu {
    background: rgba(34, 197, 94, 0.18);
    color: #86efac;
    border-color: rgba(34, 197, 94, 0.35);
}
.studio-card {
    border-radius: 14px !important;
    border: 1px solid rgba(148, 163, 184, 0.22) !important;
    padding: 14px !important;
}
.asset-checkboxes .wrap {
    max-height: 260px;
    overflow-y: auto;
    padding: 6px;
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


def list_head_images() -> List[str]:
    if not os.path.isdir(HEADS_DIR):
        return []
    result = []
    for root, _, files in os.walk(HEADS_DIR):
        for fname in sorted(files):
            if Path(fname).suffix.lower() in IMAGE_EXTS:
                result.append(os.path.join(root, fname))
    return sorted(result)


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


def render_hero_html() -> str:
    n_heads = len(scan_assets(HEADS_DIR))
    n_inputs = len(scan_assets(INPUTS_DIR))
    n_outputs = len(scan_assets(OUTPUTS_DIR))
    gpu_class = "gpu" if EXECUTION_PROVIDER == "cuda" else ""
    gpu_label = "GPU · CUDA" if EXECUTION_PROVIDER == "cuda" else "CPU 模式"
    return f"""
    <div class="studio-hero">
      <h1>Roop AIGC 人物资产工作台</h1>
      <p>单人物克隆至多场景白模动作视频 · 实时逐帧进度 · 云端资产库管理</p>
      <div class="studio-pills">
        <span class="studio-pill {gpu_class}">⚡ {gpu_label}</span>
        <span class="studio-pill">👤 人物库: {n_heads}</span>
        <span class="studio-pill">🎞️ 上传素材: {n_inputs}</span>
        <span class="studio-pill">🎬 生成产物: {n_outputs}</span>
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
        return gr.update(choices=list_head_images()), "请先上传人物头像图片", render_hero_html()
    ext = Path(head_image_fp).suffix.lower() or ".png"
    safe_name = sanitize_name(character_name or Path(head_image_fp).stem, fallback="character")
    dst = os.path.join(HEADS_DIR, f"{safe_name}{ext}")
    shutil.copy2(head_image_fp, dst)
    choices = list_head_images()
    return gr.update(choices=choices, value=dst), f"已保存到人物库: {os.path.basename(dst)}", render_hero_html()


def on_dropdown_select(selected_path):
    return gr.update(choices=list_head_images()), selected_path


def refresh_heads():
    return gr.update(choices=list_head_images()), gr.update(choices=list_subfolders(OUTPUTS_DIR)), render_hero_html()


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
    return output_fp, f"完成: {os.path.relpath(output_fp, OUTPUTS_DIR)}\n\n{log_text[-1500:]}", render_hero_html()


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
    return output_fp, f"完成: {os.path.relpath(output_fp, OUTPUTS_DIR)}\n\n{log_text[-2000:]}", render_hero_html()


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
    logs = [f"开始批量处理：共 {total} 个视频，人物={os.path.basename(head_image_fp)}，输出目录={os.path.relpath(batch_dir, OUTPUTS_DIR)}"]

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
    else:
        logs.append(f"\n处理结束：成功 0/{total}，请检查日志")

    return zip_path, succeeded_files, "\n".join(logs), render_hero_html()


# ---------------------------------------------------------------------------
# Asset Library Handlers
# ---------------------------------------------------------------------------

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
    total_mb = sum(it["size_mb"] for it in items)
    summary = f"共 {len(items)} 个文件，合计 {total_mb:.1f} MB（目录: {base_dir}）"

    return (
        gr.update(choices=filter_choices, value=folder_filter),
        gr.update(choices=subfolders, value=subfolders[0] if subfolders else "."),
        table_rows,
        gr.update(choices=rel_choices, value=[]),
        gr.update(choices=rel_choices, value=rel_choices[0] if rel_choices else None),
        summary,
        gr.update(choices=list_subfolders(OUTPUTS_DIR)),
        render_hero_html(),
    )


def preview_asset(category: str, rel_path: Optional[str]):
    if not rel_path:
        return None, None, None, "未选择文件"
    base_dir = CATEGORY_DIRS.get(category, OUTPUTS_DIR)
    full_path = os.path.join(base_dir, rel_path)
    if not is_within_dir(full_path, base_dir) or not os.path.isfile(full_path):
        return None, None, None, f"文件不存在: {rel_path}"

    ext = Path(full_path).suffix.lower()
    size_mb = os.path.getsize(full_path) / (1024 * 1024)
    info = f"{rel_path} ({size_mb:.2f} MB)"
    if ext in VIDEO_EXTS:
        return full_path, None, full_path, info
    if ext in IMAGE_EXTS:
        return None, full_path, full_path, info
    return None, None, full_path, info


def on_asset_table_select(category: str, table_data, evt: gr.SelectData):
    if evt is None or evt.index is None:
        return gr.update(), None, None, None, "未选择文件"
    row_idx = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
    rows = table_data.values.tolist() if hasattr(table_data, "values") else (table_data or [])
    if row_idx < 0 or row_idx >= len(rows):
        return gr.update(), None, None, None, "未选择文件"
    rel_path = rows[row_idx][5]
    vid, img, dl, info = preview_asset(category, rel_path)
    return gr.update(value=rel_path), vid, img, dl, info


def create_asset_folder(category: str, new_folder_name: str, current_filter: str):
    base_dir = CATEGORY_DIRS.get(category, OUTPUTS_DIR)
    cleaned = sanitize_name(new_folder_name, fallback="")
    if not cleaned:
        res = refresh_asset_view(category, current_filter)
        return (*res, "", "请输入有效的文件夹名称")
    target = os.path.join(base_dir, cleaned)
    if not is_within_dir(target, base_dir):
        res = refresh_asset_view(category, current_filter)
        return (*res, "", "非法文件夹路径")
    os.makedirs(target, exist_ok=True)
    res = refresh_asset_view(category, cleaned)
    return (*res, "", f"已创建文件夹: {cleaned}")


def move_selected_assets(category: str, selected_rels: List[str], dest_folder: str, current_filter: str):
    base_dir = CATEGORY_DIRS.get(category, OUTPUTS_DIR)
    if not selected_rels:
        res = refresh_asset_view(category, current_filter)
        return (*res, "请先勾选要移动的文件")
    dest_dir = base_dir if dest_folder in ("", ".", None) else os.path.join(base_dir, dest_folder)
    if not is_within_dir(dest_dir, base_dir):
        res = refresh_asset_view(category, current_filter)
        return (*res, "目标文件夹路径非法")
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

    res = refresh_asset_view(category, current_filter)
    return (*res, f"已移动 {moved} 个文件到文件夹 '{dest_folder}'")


def rename_selected_asset(category: str, selected_rels: List[str], new_name: str, current_filter: str):
    base_dir = CATEGORY_DIRS.get(category, OUTPUTS_DIR)
    if not selected_rels or len(selected_rels) != 1:
        res = refresh_asset_view(category, current_filter)
        return (*res, "", "重命名时请只勾选 1 个文件")
    src = os.path.join(base_dir, selected_rels[0])
    if not is_within_dir(src, base_dir) or not os.path.isfile(src):
        res = refresh_asset_view(category, current_filter)
        return (*res, "", "源文件不存在")
    cleaned = sanitize_name(new_name, fallback="")
    if not cleaned:
        res = refresh_asset_view(category, current_filter)
        return (*res, "", "请输入新文件名")
    orig_ext = Path(src).suffix
    if not Path(cleaned).suffix and orig_ext:
        cleaned += orig_ext
    dst = os.path.join(os.path.dirname(src), cleaned)
    if not is_within_dir(dst, base_dir):
        res = refresh_asset_view(category, current_filter)
        return (*res, "", "目标文件名非法")
    if os.path.exists(dst):
        res = refresh_asset_view(category, current_filter)
        return (*res, "", f"同名文件已存在: {cleaned}")
    os.rename(src, dst)
    res = refresh_asset_view(category, current_filter)
    return (*res, "", f"已重命名为: {cleaned}")


def delete_selected_assets(category: str, selected_rels: List[str], current_filter: str):
    base_dir = CATEGORY_DIRS.get(category, OUTPUTS_DIR)
    if not selected_rels:
        res = refresh_asset_view(category, current_filter)
        return (*res, "请先勾选要删除的文件")
    deleted = 0
    for rel in selected_rels:
        src = os.path.join(base_dir, rel)
        if is_within_dir(src, base_dir) and os.path.isfile(src):
            os.remove(src)
            deleted += 1
    res = refresh_asset_view(category, current_filter)
    return (*res, f"已删除 {deleted} 个文件")


def send_asset_to_workspace(category: str, rel_path: Optional[str]):
    if not rel_path:
        return gr.update(), gr.update(), gr.update(), "请先选择要载入的文件"
    base_dir = CATEGORY_DIRS.get(category, OUTPUTS_DIR)
    full_path = os.path.join(base_dir, rel_path)
    if not is_within_dir(full_path, base_dir) or not os.path.isfile(full_path):
        return gr.update(), gr.update(), gr.update(), "文件不存在"
    ext = Path(full_path).suffix.lower()
    if category == "AI 人物库 (heads)" and ext in IMAGE_EXTS:
        return full_path, gr.update(), gr.update(), f"已载入为当前 AI 人物头像: {os.path.basename(full_path)}"
    if ext in VIDEO_EXTS:
        return gr.update(), gr.update(), full_path, f"已载入到「单图 / 单视频换脸」目标视频: {os.path.basename(full_path)}"
    if ext in IMAGE_EXTS:
        return gr.update(), full_path, gr.update(), f"已载入到「单图 / 单视频换脸」目标图片: {os.path.basename(full_path)}"
    return gr.update(), gr.update(), gr.update(), "该文件类型不支持直接载入换脸"


# ---------------------------------------------------------------------------
# UI Layout
# ---------------------------------------------------------------------------

def build_demo():
    with gr.Blocks(title="Roop AIGC 人物资产工作台") as demo:
        hero_html = gr.HTML(render_hero_html())

        # 顶部公共工作区：AI 人物选择 + 常用开关 + 折叠高级参数
        with gr.Group(elem_classes=["studio-card"]):
            with gr.Row():
                with gr.Column(scale=1, min_width=260):
                    head_image_fp = gr.Image(
                        label="当前 AI 人物头像（可直接上传或从人物库选取）",
                        type="filepath",
                        height=230,
                    )
                with gr.Column(scale=2):
                    with gr.Row():
                        dropdown = gr.Dropdown(
                            choices=list_head_images(),
                            label="从人物库 (heads/) 快速切换",
                            interactive=True,
                            scale=3,
                        )
                        btn_refresh_head = gr.Button("🔄 刷新", scale=1)
                    with gr.Row():
                        character_name = gr.Textbox(
                            label="保存当前头像到人物库",
                            placeholder="输入人物名称，例如: hero_v1",
                            scale=2,
                        )
                        btn_save_head = gr.Button("💾 保存人物", variant="secondary", scale=1)
                        head_status = gr.Textbox(label="状态", interactive=False, lines=1, scale=2)

                    with gr.Row():
                        enhancer_checkbox = gr.Checkbox(
                            value=False,
                            label="✨ GFPGAN 面部增强（怼脸特写推荐）",
                        )
                        use_many_faces = gr.Checkbox(
                            value=True,
                            label="👥 开启 many-faces（动作大/多人推荐）",
                        )
                        output_folder_dropdown = gr.Dropdown(
                            choices=list_subfolders(OUTPUTS_DIR),
                            value=".",
                            allow_custom_value=True,
                            label="📁 输出归档文件夹（可手输新名称）",
                        )

                    with gr.Accordion("⚙️ 高级参数设置", open=False):
                        with gr.Row():
                            keep_fps_checkbox = gr.Checkbox(value=True, label="保持原视频帧率 (keep-fps)")
                            skip_nonswap_checkbox = gr.Checkbox(value=False, label="剔除未替换成功的帧 (skip_nonswap_frame)")
                            auto_archive_checkbox = gr.Checkbox(value=True, label="自动归档上传素材到 inputs/ 资产库")
                        with gr.Row():
                            face_sim_dist = gr.Number(
                                value=DEFAULT_FACE_SIM_DIST,
                                label="FACE_SIM_DIST（单人建议 0.95）",
                            )
                            threads_slider = gr.Slider(
                                minimum=1,
                                maximum=24,
                                step=1,
                                value=DEFAULT_THREADS,
                                label="执行线程数（T4 建议 8，A100 可开 16）",
                            )

        with gr.Tabs():
            # Tab 1: Single Image / Video
            with gr.Tab("🎬 单图 / 单视频换脸"):
                with gr.Row():
                    with gr.Column(scale=1, elem_classes=["studio-card"]):
                        gr.Markdown("### 1. 上传目标素材")
                        target_video = gr.Video(label="目标动作视频", height=290)
                        btn_video = gr.Button("🚀 开始视频换脸", variant="primary", size="lg")
                        with gr.Accordion("🖼️ 单张图片换脸（点击展开）", open=False):
                            target_image_fp = gr.Image(label="目标图片", type="filepath", height=240)
                            btn_image = gr.Button("🖼️ 开始图片换脸", variant="secondary")

                    with gr.Column(scale=1, elem_classes=["studio-card"]):
                        gr.Markdown("### 2. 生成结果")
                        output_video = gr.Video(label="换脸结果视频", height=290)
                        output_image = gr.Image(label="换脸结果图片", type="filepath", height=220)
                        with gr.Accordion("📋 运行日志", open=False):
                            single_log = gr.Textbox(label="详细输出", lines=8, interactive=False)

            # Tab 2: Batch Videos
            with gr.Tab("📦 批量动作视频生成"):
                with gr.Row():
                    with gr.Column(scale=1, elem_classes=["studio-card"]):
                        gr.Markdown("### 批量上传白模动作视频")
                        batch_videos_input = gr.File(
                            label="一次多选多个动作视频（mp4 / mov / mkv 等）",
                            file_count="multiple",
                            file_types=["video"],
                        )
                        btn_batch = gr.Button("🚀 开始批量换脸（带实时进度）", variant="primary", size="lg")
                    with gr.Column(scale=1, elem_classes=["studio-card"]):
                        gr.Markdown("### 批量产出下载")
                        batch_zip_output = gr.File(label="📦 一键打包下载全部结果 (.zip)")
                        batch_files_output = gr.Files(label="🎬 单个结果视频列表")
                batch_log = gr.Textbox(label="批量处理日志", lines=8, interactive=False)

            # Tab 3: Asset Library
            with gr.Tab("🗂️ 资产库管理"):
                with gr.Group(elem_classes=["studio-card"]):
                    with gr.Row():
                        asset_category = gr.Radio(
                            choices=list(CATEGORY_DIRS.keys()),
                            value="生成产物 (outputs)",
                            label="资产分类",
                            scale=3,
                        )
                        asset_folder_filter = gr.Dropdown(
                            choices=["全部"] + list_subfolders(OUTPUTS_DIR),
                            value="全部",
                            label="按文件夹筛选",
                            scale=2,
                        )
                        btn_asset_refresh = gr.Button("🔄 刷新列表", scale=1)

                    with gr.Row():
                        new_folder_input = gr.Textbox(
                            label="新建分类文件夹（例如: 武打CG / 吃饭 / 练功）",
                            placeholder="输入文件夹名",
                            scale=3,
                        )
                        btn_create_folder = gr.Button("➕ 新建文件夹", scale=1)
                        asset_summary = gr.Textbox(label="库统计", interactive=False, lines=1, scale=3)

                with gr.Row():
                    # Left: Table + Multi-select + Management Actions
                    with gr.Column(scale=3, elem_classes=["studio-card"]):
                        asset_table = gr.Dataframe(
                            headers=["文件名", "文件夹", "类型", "大小", "修改时间", "相对路径"],
                            datatype=["str", "str", "str", "str", "str", "str"],
                            interactive=False,
                            label="资产列表（点击任意行右侧实时预览）",
                        )
                        asset_multiselect = gr.CheckboxGroup(
                            choices=[],
                            label="勾选要批量管理的文件",
                            elem_classes=["asset-checkboxes"],
                        )
                        with gr.Row():
                            move_dest_folder = gr.Dropdown(
                                choices=list_subfolders(OUTPUTS_DIR),
                                value=".",
                                label="归档目标文件夹",
                                scale=2,
                            )
                            btn_move_assets = gr.Button("📁 移动选中", variant="secondary", scale=1)
                            btn_delete_assets = gr.Button("🗑️ 删除选中", variant="stop", scale=1)
                        with gr.Row():
                            rename_input = gr.Textbox(
                                label="重命名（仅勾选 1 个文件时生效）",
                                placeholder="输入新文件名（可省略扩展名）",
                                scale=3,
                            )
                            btn_rename_asset = gr.Button("✏️ 重命名", scale=1)
                        asset_op_status = gr.Textbox(label="操作反馈", interactive=False, lines=1)

                    # Right: Live Preview + Quick Reuse
                    with gr.Column(scale=2, elem_classes=["studio-card"]):
                        gr.Markdown("### 实时预览与复用")
                        preview_selector = gr.Dropdown(choices=[], label="选择预览文件", interactive=True)
                        preview_info = gr.Textbox(label="文件信息", interactive=False, lines=1)
                        preview_video = gr.Video(label="视频预览", height=260)
                        preview_image = gr.Image(label="图片预览", type="filepath", height=200)
                        with gr.Row():
                            preview_download = gr.File(label="下载原文件")
                        btn_send_to_work = gr.Button("⚡ 载入到工作区（设为人物头像或目标视频）", variant="primary")

        # -------------------------------------------------------------------
        # Event Bindings
        # -------------------------------------------------------------------
        dropdown.change(on_dropdown_select, inputs=[dropdown], outputs=[dropdown, head_image_fp])
        btn_save_head.click(
            save_head_to_library,
            inputs=[head_image_fp, character_name],
            outputs=[dropdown, head_status, hero_html],
        )
        btn_refresh_head.click(
            refresh_heads,
            outputs=[dropdown, output_folder_dropdown, hero_html],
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
            outputs=[output_image, single_log, hero_html],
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
            outputs=[output_video, single_log, hero_html],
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

        # Asset Library Bindings
        asset_refresh_outputs = [
            asset_folder_filter,
            move_dest_folder,
            asset_table,
            asset_multiselect,
            preview_selector,
            asset_summary,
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
            outputs=[*asset_refresh_outputs, new_folder_input, asset_op_status],
        )
        btn_move_assets.click(
            move_selected_assets,
            inputs=[asset_category, asset_multiselect, move_dest_folder, asset_folder_filter],
            outputs=[*asset_refresh_outputs, asset_op_status],
        )
        btn_rename_asset.click(
            rename_selected_asset,
            inputs=[asset_category, asset_multiselect, rename_input, asset_folder_filter],
            outputs=[*asset_refresh_outputs, rename_input, asset_op_status],
        )
        btn_delete_assets.click(
            delete_selected_assets,
            inputs=[asset_category, asset_multiselect, asset_folder_filter],
            outputs=[*asset_refresh_outputs, asset_op_status],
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
            outputs=[head_image_fp, target_image_fp, target_video, asset_op_status],
        )

        # Auto-load asset library on initial page load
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

    theme = gr.themes.Soft(
        primary_hue="indigo",
        secondary_hue="slate",
        neutral_hue="slate",
        radius_size="lg",
        spacing_size="md",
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
