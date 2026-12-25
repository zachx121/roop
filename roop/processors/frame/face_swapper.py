from typing import Any, List, Callable
import cv2
import insightface
import threading
import os
import numpy as np
import roop.globals
import roop.processors.frame.core
from roop.core import update_status
from roop.face_analyser import get_one_face, get_many_faces, find_similar_face, get_average_face
from roop.face_reference import get_face_reference, set_face_reference, clear_face_reference
from roop.typing import Face, Frame
from roop.utilities import conditional_download, resolve_relative_path, is_image, is_video

FACE_SWAPPER = None
THREAD_LOCK = threading.Lock()
NAME = 'ROOP.FACE-SWAPPER'


def get_face_swapper() -> Any:
    global FACE_SWAPPER

    with THREAD_LOCK:
        if FACE_SWAPPER is None:
            model_path = resolve_relative_path('../models/inswapper_128.onnx')
            FACE_SWAPPER = insightface.model_zoo.get_model(model_path, providers=roop.globals.execution_providers)
    return FACE_SWAPPER


def clear_face_swapper() -> None:
    global FACE_SWAPPER

    FACE_SWAPPER = None


def pre_check() -> bool:
    download_directory_path = resolve_relative_path('../models')
    conditional_download(download_directory_path,
                         ['https://huggingface.co/CountFloyd/deepfake/resolve/main/inswapper_128.onnx'])
    return True


def _get_active_source_paths(fallback_source_path: str = None) -> List[str]:
    paths = [p for p in (roop.globals.source_paths or []) if p]
    if not paths and fallback_source_path:
        paths = [fallback_source_path]
    elif not paths and roop.globals.source_path:
        paths = [roop.globals.source_path]
    return paths


def pre_start() -> bool:
    source_paths = _get_active_source_paths()
    if not source_paths or not any(is_image(p) for p in source_paths):
        update_status('Select an image for source path.', NAME)
        return False
    elif not get_average_face(source_paths):
        update_status('No face in source path detected.', NAME)
        return False
    if not is_image(roop.globals.target_path) and not is_video(roop.globals.target_path):
        update_status('Select an image or video for target path.', NAME)
        return False
    return True


def post_process() -> None:
    clear_face_swapper()
    clear_face_reference()


def swap_face(source_face: Face, target_face: Face, temp_frame: Frame) -> Frame:
    return get_face_swapper().get(temp_frame, target_face, source_face, paste_back=True)


def process_frame(source_face: Face, reference_face: Face, temp_frame: Frame) -> (Frame,bool):
    is_swapped = False
    if roop.globals.many_faces:
        many_faces = get_many_faces(temp_frame)
        if many_faces:
            for target_face in many_faces:
                temp_frame = swap_face(source_face, target_face, temp_frame)
            is_swapped = True
    else:
        target_face = find_similar_face(temp_frame, reference_face)
        if target_face:
            temp_frame = swap_face(source_face, target_face, temp_frame)
            is_swapped = True
    return temp_frame, is_swapped


def process_frames(source_path: str, temp_frame_paths: List[str], update: Callable[[], None]) -> None:
    source_face = get_average_face(_get_active_source_paths(source_path))
    reference_face = None if roop.globals.many_faces else get_face_reference()
    nonswap_frame_paths = []
    for temp_frame_path in temp_frame_paths:
        temp_frame = cv2.imread(temp_frame_path)
        # 每一帧都重新提取reference_face
        # reference_face = get_one_face(temp_frame, roop.globals.reference_face_position)
        # set_face_reference(reference_face)
        result, is_swapped = process_frame(source_face, reference_face, temp_frame)
        # 每一帧检查是否实现替换
        # if np.array_equal(result, temp_frame):
        if not is_swapped:
            nonswap_frame_paths.append(temp_frame_path)
        cv2.imwrite(temp_frame_path, result)
        if update:
            update()

    # 未实现替换的帧剔除掉
    print("未完成替换的帧(%s/%s): %s" % (len(nonswap_frame_paths), len(temp_frame_paths), " ".join([os.path.basename(p) for p in nonswap_frame_paths])))
    if roop.globals.skip_nonswap_frame and len(nonswap_frame_paths) > 0:
        # print(f">>> 未实现替换的帧剔除掉 (e.g. {nonswap_frame_paths[0]})")
        for p in nonswap_frame_paths:
            if os.path.exists(p):
                os.remove(p)


def process_image(source_path: str, target_path: str, output_path: str) -> None:
    source_face = get_average_face(_get_active_source_paths(source_path))
    target_frame = cv2.imread(target_path)
    reference_face = None if roop.globals.many_faces else get_one_face(target_frame,
                                                                       roop.globals.reference_face_position)
    result, is_swapped = process_frame(source_face, reference_face, target_frame)
    cv2.imwrite(output_path, result)


def process_video(source_path: str, temp_frame_paths: List[str]) -> None:
    if not roop.globals.many_faces and not get_face_reference():
        reference_frame = cv2.imread(temp_frame_paths[roop.globals.reference_frame_number])
        reference_face = get_one_face(reference_frame, roop.globals.reference_face_position)
        set_face_reference(reference_face)
    roop.processors.frame.core.process_video(source_path, temp_frame_paths, process_frames)
