import json
import os
import queue
import shutil
import subprocess
import tempfile
import threading
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm

import roop.globals
from roop.face_analyser import get_average_face, get_face_analyser, get_one_face
from roop.face_reference import clear_face_reference, set_face_reference
from roop.processors.frame import face_enhancer, face_swapper
from roop.utilities import detect_fps, is_video, run_ffmpeg


def probe_video_info(target_path: str) -> Tuple[int, int, float, int]:
    """Return (width, height, fps, total_frames) via ffprobe."""
    cmd = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,nb_frames,duration",
        "-show_entries", "format=duration",
        "-of", "json",
        target_path,
    ]
    raw = subprocess.check_output(cmd, text=True)
    data = json.loads(raw)
    stream = data["streams"][0]
    width = int(stream["width"])
    height = int(stream["height"])
    fps = detect_fps(target_path) if roop.globals.keep_fps else 30.0

    total_frames = 0
    nb_frames = stream.get("nb_frames")
    if nb_frames and str(nb_frames).isdigit() and roop.globals.keep_fps:
        total_frames = int(nb_frames)
    else:
        dur_str = stream.get("duration") or data.get("format", {}).get("duration")
        if dur_str:
            try:
                total_frames = max(int(round(float(dur_str) * fps)), 1)
            except ValueError:
                total_frames = 0
    return width, height, float(fps), total_frames


def _start_decoder(target_path: str, fps: float, stderr_file) -> subprocess.Popen:
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", roop.globals.log_level,
        "-hwaccel", "auto",
        "-i", target_path,
        "-vf", f"fps={fps}",
        "-f", "rawvideo",
        "-pix_fmt", "bgr24",
        "-",
    ]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=stderr_file, bufsize=10**7)


def _probe_nvenc_usable(encoder: str) -> bool:
    """Actually test-encode 1 dummy frame to verify hardware NVENC exists (A100/H100 lack NVENC)."""
    try:
        res = subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel", "error",
                "-f", "lavfi",
                "-i", "color=black:s=64x64:d=0.04",
                "-frames:v", "1",
                "-c:v", encoder,
                "-f", "null",
                "-",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        return res.returncode == 0
    except Exception:
        return False


def _drain_queue(q: "queue.Queue") -> None:
    while True:
        try:
            q.get_nowait()
        except queue.Empty:
            break


def _put_with_stop(q: "queue.Queue", item, stop_event: threading.Event, timeout: float = 0.5) -> bool:
    while not stop_event.is_set():
        try:
            q.put(item, timeout=timeout)
            return True
        except queue.Full:
            continue
    return False


def _get_with_stop(q: "queue.Queue", stop_event: threading.Event, timeout: float = 0.5):
    while not stop_event.is_set():
        try:
            return True, q.get(timeout=timeout)
        except queue.Empty:
            continue
    return False, None


def _start_encoder(
    output_video_path: str,
    width: int,
    height: int,
    fps: float,
    stderr_file,
    encoder_override: Optional[str] = None,
) -> subprocess.Popen:
    encoder = encoder_override or roop.globals.output_video_encoder
    if encoder in ("h264_nvenc", "hevc_nvenc") and not _probe_nvenc_usable(encoder):
        print(f"[ROOP.PIPELINE] Hardware encoder {encoder} unavailable on this GPU, falling back to libx264", flush=True)
        encoder = "libx264"
    quality = (roop.globals.output_video_quality + 1) * 51 // 100
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", roop.globals.log_level,
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{width}x{height}",
        "-r", str(fps),
        "-i", "-",
        "-c:v", encoder,
    ]
    if encoder in ("libx264", "libx265", "libvpx-vp9"):
        cmd.extend(["-crf", str(quality)])
    elif encoder in ("h264_nvenc", "hevc_nvenc"):
        cmd.extend(["-cq", str(quality), "-preset", "p4"])
    cmd.extend(["-pix_fmt", "yuv420p", output_video_path])
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=stderr_file, bufsize=10**7)


def run_streaming_video_pipeline(update_status) -> bool:
    """
    Zero-disk 3-stage overlapped video pipeline:
      Stage 1 (Decoder thread): ffmpeg decode -> bounded RAM queue (q_in)
      Stage 2 (GPU workers):    q_in -> face_swapper (+ optional face_enhancer) -> q_out
      Stage 3 (Encoder thread): q_out -> chronological reorder -> ffmpeg NVENC/x264 pipe
    """
    source_path = roop.globals.source_path
    target_path = roop.globals.target_path
    output_path = roop.globals.output_path
    use_swapper = "face_swapper" in roop.globals.frame_processors
    use_enhancer = "face_enhancer" in roop.globals.frame_processors
    num_workers = max(int(roop.globals.execution_threads), 1)

    width, height, fps, total_frames = probe_video_info(target_path)
    frame_bytes = width * height * 3
    active_encoder = roop.globals.output_video_encoder
    if active_encoder in ("h264_nvenc", "hevc_nvenc") and not _probe_nvenc_usable(active_encoder):
        update_status(
            f"Hardware encoder {active_encoder} unavailable on this GPU, falling back to libx264",
            "ROOP.PIPELINE",
        )
        active_encoder = "libx264"
        roop.globals.output_video_encoder = active_encoder

    update_status(
        f"Streaming zero-disk pipeline: {width}x{height} @ {fps:.2f} FPS, "
        f"~{total_frames or '?'} frames, {num_workers} workers, encoder={active_encoder}",
        "ROOP.PIPELINE",
    )

    # Pre-load models once on main thread to avoid race conditions
    source_face = None
    if use_swapper:
        get_face_analyser()
        face_swapper.get_face_swapper()
        src_list = [p for p in (roop.globals.source_paths or []) if p] or ([source_path] if source_path else [])
        source_face = get_average_face(src_list)
        if source_face is None:
            update_status("No face in source path detected.", "ROOP.PIPELINE")
            return False
    if use_enhancer:
        face_enhancer.get_face_enhancer()

    # Temp video file on local /tmp (fast local SSD, not Google Drive FUSE)
    tmp_dir = tempfile.mkdtemp(prefix="roop_stream_")
    temp_video_path = os.path.join(tmp_dir, "temp_encoded.mp4")

    q_in: "queue.Queue[Optional[Tuple[int, np.ndarray]]]" = queue.Queue(maxsize=max(12, num_workers * 3))
    q_out: "queue.Queue[Optional[Tuple[int, Optional[np.ndarray]]]]" = queue.Queue(maxsize=max(12, num_workers * 3))
    stop_event = threading.Event()
    errors: list = []

    ref_face_holder: Dict[str, object] = {"face": None}
    ref_ready = threading.Event()
    if roop.globals.many_faces or not use_swapper:
        ref_ready.set()

    dec_err_path = os.path.join(tmp_dir, "dec.err")
    enc_err_path = os.path.join(tmp_dir, "enc.err")
    dec_err_f = open(dec_err_path, "wb")
    enc_err_f = open(enc_err_path, "wb")
    decoder = _start_decoder(target_path, fps, dec_err_f)
    encoder = _start_encoder(temp_video_path, width, height, fps, enc_err_f, encoder_override=active_encoder)

    nonswap_count = 0
    nonswap_lock = threading.Lock()

    def abort_pipeline(reason: Optional[str] = None) -> None:
        if reason:
            errors.append(reason)
        stop_event.set()
        if not ref_ready.is_set():
            ref_ready.set()
        try:
            if decoder.poll() is None:
                decoder.terminate()
        except Exception:
            pass
        _drain_queue(q_in)
        _drain_queue(q_out)

    def decoder_worker():
        idx = 0
        try:
            assert decoder.stdout is not None
            while not stop_event.is_set():
                buf = decoder.stdout.read(frame_bytes)
                if not buf or len(buf) < frame_bytes:
                    break
                frame = np.frombuffer(buf, dtype=np.uint8).reshape((height, width, 3)).copy()
                if not ref_ready.is_set() and idx == roop.globals.reference_frame_number:
                    rf = get_one_face(frame, roop.globals.reference_face_position)
                    set_face_reference(rf)
                    ref_face_holder["face"] = rf
                    ref_ready.set()
                if not _put_with_stop(q_in, (idx, frame), stop_event):
                    break
                idx += 1
        except Exception as exc:
            abort_pipeline(f"Decoder error: {exc}")
        finally:
            if not ref_ready.is_set():
                ref_ready.set()
            if not stop_event.is_set():
                for _ in range(num_workers):
                    if not _put_with_stop(q_in, None, stop_event):
                        break

    def inference_worker():
        nonlocal nonswap_count
        while not ref_ready.wait(timeout=0.5):
            if stop_event.is_set():
                return
        reference_face = ref_face_holder["face"]
        try:
            while not stop_event.is_set():
                ok, item = _get_with_stop(q_in, stop_event)
                if not ok or item is None:
                    break
                idx, frame = item
                out_frame: Optional[np.ndarray] = frame
                if use_swapper:
                    out_frame, is_swapped = face_swapper.process_frame(source_face, reference_face, out_frame)
                    if not is_swapped:
                        with nonswap_lock:
                            nonswap_count += 1
                        if roop.globals.skip_nonswap_frame:
                            out_frame = None
                if out_frame is not None and use_enhancer:
                    out_frame = face_enhancer.process_frame(None, None, out_frame)
                if not _put_with_stop(q_out, (idx, out_frame), stop_event):
                    break
        except Exception as exc:
            abort_pipeline(f"Inference error: {exc}")
        finally:
            if not stop_event.is_set():
                _put_with_stop(q_out, None, stop_event)

    def encoder_worker():
        pending: Dict[int, Optional[np.ndarray]] = {}
        next_idx = 0
        done_workers = 0
        progress_bar_format = "{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]"
        pbar = tqdm(
            total=total_frames or None,
            desc="Processing",
            unit="frame",
            dynamic_ncols=True,
            bar_format=progress_bar_format,
        )
        try:
            assert encoder.stdin is not None
            while not stop_event.is_set():
                ok, item = _get_with_stop(q_out, stop_event)
                if not ok:
                    break
                if item is None:
                    done_workers += 1
                    if done_workers >= num_workers:
                        break
                    continue
                idx, frame = item
                pending[idx] = frame
                while next_idx in pending and not stop_event.is_set():
                    ready_frame = pending.pop(next_idx)
                    if ready_frame is not None:
                        encoder.stdin.write(ready_frame.tobytes())
                    next_idx += 1
                    pbar.update(1)
            # Flush any remaining buffered frames when exiting cleanly
            if not stop_event.is_set():
                for k in sorted(pending.keys()):
                    ready_frame = pending.pop(k)
                    if ready_frame is not None:
                        encoder.stdin.write(ready_frame.tobytes())
                        pbar.update(1)
        except Exception as exc:
            abort_pipeline(f"Encoder error: {exc}")
        finally:
            pbar.close()
            try:
                if encoder.stdin:
                    encoder.stdin.close()
            except Exception:
                pass
            if stop_event.is_set():
                _drain_queue(q_in)
                _drain_queue(q_out)

    try:
        update_status("Progressing...", "ROOP.FACE-SWAPPER")
        t_dec = threading.Thread(target=decoder_worker, daemon=True)
        t_workers = [threading.Thread(target=inference_worker, daemon=True) for _ in range(num_workers)]
        t_enc = threading.Thread(target=encoder_worker, daemon=True)

        t_dec.start()
        for t in t_workers:
            t.start()
        t_enc.start()

        t_dec.join()
        for t in t_workers:
            t.join()
        t_enc.join()

        if stop_event.is_set():
            _drain_queue(q_in)
            _drain_queue(q_out)
            for p in (decoder, encoder):
                try:
                    if p.poll() is None:
                        p.terminate()
                except Exception:
                    pass

        for p in (decoder, encoder):
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait(timeout=3)
        enc_rc = encoder.returncode if encoder.returncode is not None else -1
        dec_err_f.close()
        enc_err_f.close()
        dec_err = open(dec_err_path, "r", encoding="utf-8", errors="ignore").read() if os.path.exists(dec_err_path) else ""
        enc_err = open(enc_err_path, "r", encoding="utf-8", errors="ignore").read() if os.path.exists(enc_err_path) else ""

        if errors or enc_rc != 0 or not os.path.isfile(temp_video_path):
            update_status(f"Pipeline failed: errors={errors} enc_rc={enc_rc} enc_err={enc_err[-300:]} dec_err={dec_err[-200:]}", "ROOP.PIPELINE")
            return False

        if nonswap_count > 0:
            update_status(f"未完成替换的帧数: {nonswap_count}", "ROOP.FACE-SWAPPER")

        # Stage 4: Restore audio (stream copy, <1s)
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        if roop.globals.skip_audio:
            update_status("Skipping audio...")
            shutil.move(temp_video_path, output_path)
        else:
            update_status("Restoring audio...")
            mux_ok = run_ffmpeg([
                "-i", temp_video_path,
                "-i", target_path,
                "-c:v", "copy",
                "-map", "0:v:0",
                "-map", "1:a:0?",
                "-shortest",
                "-y", output_path,
            ])
            if not mux_ok or not os.path.isfile(output_path):
                shutil.move(temp_video_path, output_path)

        if is_video(output_path):
            update_status("Processing to video succeed!")
            return True
        update_status("Processing to video failed!")
        return False
    finally:
        if use_swapper:
            face_swapper.post_process()
        if use_enhancer:
            face_enhancer.post_process()
        clear_face_reference()
        shutil.rmtree(tmp_dir, ignore_errors=True)
