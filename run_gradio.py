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

import gradio as gr
import onnxruntime

HEADS_DIR = os.path.abspath("heads")
OUTPUTS_DIR = os.path.abspath("outputs")
os.makedirs(HEADS_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)

DEFAULT_FACE_SIM_DIST = 0.95  # default 0.85, 单人视频时调大让替换更稳定，避免某些帧没替换到

TQDM_RE = re.compile(r"(\d+)/(\d+)\s+\[([^,\]]+)(?:,\s*([^,\]]+))?")


def detect_default_provider() -> str:
    providers = [p.replace("ExecutionProvider", "").lower() for p in onnxruntime.get_available_providers()]
    if "cuda" in providers:
        return "cuda"
    return "cpu"


EXECUTION_PROVIDER = detect_default_provider()
DEFAULT_THREADS = 8 if EXECUTION_PROVIDER == "cuda" else 4


def list_head_images():
    exts = (".jpeg", ".jpg", ".png", ".webp")
    if not os.path.isdir(HEADS_DIR):
        return []
    files = sorted(
        f for f in os.listdir(HEADS_DIR)
        if os.path.isfile(os.path.join(HEADS_DIR, f)) and f.lower().endswith(exts)
    )
    return [os.path.join(HEADS_DIR, f) for f in files]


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


def run_roop(cmd, use_enhancer: bool = False, progress_cb=None):
    """Stream roop stdout/stderr in real time and emit stage + frame progress."""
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

            # Keep non-tqdm lines in logs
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


def save_head_to_library(head_image_fp, character_name):
    if not head_image_fp or not os.path.isfile(head_image_fp):
        return gr.update(choices=list_head_images()), "请先上传人物头像图片"
    ext = Path(head_image_fp).suffix.lower() or ".png"
    safe_name = (character_name or "").strip()
    if not safe_name:
        safe_name = Path(head_image_fp).stem
    safe_name = "".join(c for c in safe_name if c.isalnum() or c in ("-", "_", ".")).strip(".") or "character"
    dst = os.path.join(HEADS_DIR, f"{safe_name}{ext}")
    shutil.copy2(head_image_fp, dst)
    choices = list_head_images()
    return gr.update(choices=choices, value=dst), f"已保存到人物库: {os.path.basename(dst)}"


def on_dropdown_select(selected_path):
    choices = list_head_images()
    return gr.update(choices=choices), selected_path


def refresh_heads():
    return gr.update(choices=list_head_images())


def process_image(
    head_image_fp,
    target_image_fp,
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

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    head_stem = Path(head_image_fp).stem
    target_stem = Path(target_image_fp).stem
    output_fp = os.path.join(OUTPUTS_DIR, f"{head_stem}_{target_stem}_{ts}_swap.jpeg")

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
    return output_fp, f"完成: {os.path.basename(output_fp)}\n\n{log_text[-1500:]}"


def process_video(
    head_image_fp,
    target_video_fp,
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

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    head_stem = Path(head_image_fp).stem
    target_stem = Path(target_video_fp).stem
    output_fp = os.path.join(OUTPUTS_DIR, f"{head_stem}_{target_stem}_{ts}_swap.mp4")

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
    return output_fp, f"完成: {os.path.basename(output_fp)}\n\n{log_text[-2000:]}"


def process_batch_videos(
    head_image_fp,
    target_video_files,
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
    batch_dir = os.path.join(OUTPUTS_DIR, f"batch_{head_stem}_{ts}")
    os.makedirs(batch_dir, exist_ok=True)

    video_paths = [f if isinstance(f, str) else f.name for f in target_video_files]
    total = len(video_paths)
    succeeded_files = []
    logs = [f"开始批量处理：共 {total} 个视频，人物头像={os.path.basename(head_image_fp)}，provider={EXECUTION_PROVIDER}"]

    for idx, vpath in enumerate(video_paths, start=1):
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
        zip_path = os.path.join(OUTPUTS_DIR, f"batch_{head_stem}_{ts}.zip")
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as zf:
            for fp in succeeded_files:
                zf.write(fp, arcname=os.path.basename(fp))
        logs.append(f"\n全部完成：成功 {len(succeeded_files)}/{total}，已打包: {os.path.basename(zip_path)}")
    else:
        logs.append(f"\n处理结束：成功 0/{total}，请检查日志")

    return zip_path, succeeded_files, "\n".join(logs)


def build_demo():
    with gr.Blocks(title="Roop AIGC 换脸服务") as demo:
        gr.Markdown(
            f"## Roop AIGC 人物换脸服务\n"
            f"当前计算后端: `{EXECUTION_PROVIDER}` | 人物库目录: `{HEADS_DIR}` | 输出目录: `{OUTPUTS_DIR}`"
        )

        # 顶部公共区：人物头像选择 / 上传 + 参数配置
        with gr.Row():
            with gr.Column(scale=1):
                head_image_fp = gr.Image(label="源人物头像（直接上传，或从右侧人物库选择）", type="filepath", height=280)
            with gr.Column(scale=1):
                dropdown = gr.Dropdown(
                    choices=list_head_images(),
                    label="从人物库 (heads/) 选择已保存人物",
                    interactive=True,
                )
                with gr.Row():
                    character_name = gr.Textbox(label="保存为人物名（可选）", placeholder="例如: hero_v1", scale=2)
                    btn_save_head = gr.Button("保存到人物库", scale=1)
                    btn_refresh_head = gr.Button("刷新", scale=1)
                head_status = gr.Textbox(label="人物库状态", interactive=False, lines=1)

                with gr.Row():
                    enhancer_checkbox = gr.Checkbox(
                        value=False,
                        label="启用 GFPGAN 面部增强（怼脸特写推荐，速度会变慢）",
                    )
                    keep_fps_checkbox = gr.Checkbox(
                        value=True,
                        label="保持原视频帧率 (keep-fps)",
                    )
                with gr.Row():
                    use_many_faces = gr.Checkbox(
                        value=True,
                        label="开启 many-faces（动作幅度大/多人场景推荐）",
                    )
                    skip_nonswap_checkbox = gr.Checkbox(
                        value=False,
                        label="剔除未替换成功的帧 (skip_nonswap_frame)",
                    )
                with gr.Row():
                    face_sim_dist = gr.Number(
                        value=DEFAULT_FACE_SIM_DIST,
                        label="FACE_SIM_DIST（单人可调大至 0.95 提高稳定性）",
                    )
                    threads_slider = gr.Slider(
                        minimum=1,
                        maximum=24,
                        step=1,
                        value=DEFAULT_THREADS,
                        label="执行线程数（T4 建议 8，A100 可开 16）",
                    )

        with gr.Tabs():
            with gr.Tab("单图 / 单视频换脸"):
                with gr.Row():
                    target_image_fp = gr.Image(label="目标图片", type="filepath", height=300)
                    target_video = gr.Video(label="目标视频", height=300)
                with gr.Row():
                    btn_image = gr.Button("处理图片", variant="primary")
                    btn_video = gr.Button("处理视频", variant="primary")
                with gr.Row():
                    output_image = gr.Image(label="结果图片", type="filepath", height=300)
                    output_video = gr.Video(label="结果视频", height=300)
                single_log = gr.Textbox(label="运行日志", lines=6, interactive=False)

            with gr.Tab("批量视频换脸（同一人物 → 多个动作视频）"):
                batch_videos_input = gr.File(
                    label="批量上传目标动作视频（可一次多选 mp4/mov 等）",
                    file_count="multiple",
                    file_types=["video"],
                )
                btn_batch = gr.Button("开始批量处理", variant="primary")
                with gr.Row():
                    batch_zip_output = gr.File(label="打包下载全部结果 (.zip)")
                    batch_files_output = gr.Files(label="单个结果视频列表")
                batch_log = gr.Textbox(label="批量处理日志", lines=10, interactive=False)

        # 事件绑定
        dropdown.change(on_dropdown_select, inputs=[dropdown], outputs=[dropdown, head_image_fp])
        btn_save_head.click(save_head_to_library, inputs=[head_image_fp, character_name], outputs=[dropdown, head_status])
        btn_refresh_head.click(refresh_heads, outputs=[dropdown])

        btn_image.click(
            process_image,
            inputs=[head_image_fp, target_image_fp, enhancer_checkbox, use_many_faces, face_sim_dist, threads_slider],
            outputs=[output_image, single_log],
        )
        btn_video.click(
            process_video,
            inputs=[
                head_image_fp,
                target_video,
                enhancer_checkbox,
                skip_nonswap_checkbox,
                use_many_faces,
                keep_fps_checkbox,
                face_sim_dist,
                threads_slider,
            ],
            outputs=[output_video, single_log],
        )
        btn_batch.click(
            process_batch_videos,
            inputs=[
                head_image_fp,
                batch_videos_input,
                enhancer_checkbox,
                skip_nonswap_checkbox,
                use_many_faces,
                keep_fps_checkbox,
                face_sim_dist,
                threads_slider,
            ],
            outputs=[batch_zip_output, batch_files_output, batch_log],
        )

    return demo


def parse_args():
    parser = argparse.ArgumentParser(description="Launch Roop Gradio Web UI")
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

    demo = build_demo()
    demo.queue()
    demo.launch(
        server_name="0.0.0.0",
        server_port=args.port,
        share=args.share,
        auth=auth,
        allowed_paths=[HEADS_DIR, OUTPUTS_DIR],
    )
