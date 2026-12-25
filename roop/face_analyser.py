import json
import os
import threading
from typing import Any, Optional, List, Tuple
import cv2
import insightface
import numpy

import roop.globals
from roop.typing import Frame, Face

FACE_ANALYSER = None
THREAD_LOCK = threading.Lock()


def get_face_analyser() -> Any:
    global FACE_ANALYSER

    with THREAD_LOCK:
        if FACE_ANALYSER is None:
            FACE_ANALYSER = insightface.app.FaceAnalysis(
                name='buffalo_l',
                allowed_modules=['detection', 'recognition'],
                providers=roop.globals.execution_providers,
            )
            FACE_ANALYSER.prepare(ctx_id=0)
    return FACE_ANALYSER


def clear_face_analyser() -> Any:
    global FACE_ANALYSER

    FACE_ANALYSER = None


def get_one_face(frame: Frame, position: int = 0) -> Optional[Face]:
    many_faces = get_many_faces(frame)
    if many_faces:
        try:
            return many_faces[position]
        except IndexError:
            return many_faces[-1]
    return None


def get_many_faces(frame: Frame) -> Optional[List[Face]]:
    try:
        return get_face_analyser().get(frame)
    except ValueError:
        return None


def find_similar_face(frame: Frame, reference_face: Face) -> Optional[Face]:
    many_faces = get_many_faces(frame)
    if many_faces:
        for face in many_faces:
            if hasattr(face, 'normed_embedding') and hasattr(reference_face, 'normed_embedding'):
                distance = numpy.sum(numpy.square(face.normed_embedding - reference_face.normed_embedding))
                if distance < roop.globals.similar_face_distance:
                    return face
    return None


def get_companion_emb_path(path: str) -> str:
    """Return the companion .emb.json path for an image (or the path itself if already .emb.json)."""
    if path.lower().endswith(".emb.json"):
        return path
    root, _ = os.path.splitext(path)
    return root + ".emb.json"


def load_saved_face_embedding(path: str) -> Optional[Face]:
    """Load a precomputed L2-normalized Face embedding from a .emb.json file if present."""
    if not path:
        return None
    emb_path = get_companion_emb_path(path)
    if not os.path.isfile(emb_path):
        return None
    try:
        with open(emb_path, "r", encoding="utf-8") as fp:
            data = json.load(fp)
        vec = data.get("embedding")
        if not isinstance(vec, list) or len(vec) < 64:
            return None
        arr = numpy.asarray(vec, dtype=numpy.float32)
        norm = float(numpy.linalg.norm(arr))
        if norm > 0:
            arr = (arr / norm).astype(numpy.float32)
        face = insightface.app.common.Face({"embedding": arr})
        cnt = data.get("count", 1)
        avg_sim = data.get("avg_similarity")
        sim_str = f", mean_cos={float(avg_sim):.3f}" if isinstance(avg_sim, (int, float)) else ""
        print(
            f"[ROOP.FACE-ANALYSER] Loaded precomputed norm embedding: "
            f"{os.path.basename(emb_path)} (count={cnt}{sim_str})",
            flush=True,
        )
        return face
    except Exception as exc:
        print(f"[ROOP.FACE-ANALYSER] Warning: failed to load {emb_path}: {exc}", flush=True)
        return None


def compute_average_embedding_stats(source_paths: List[str]) -> Tuple[Optional[Face], List[dict], float]:
    """Extract faces (or precomputed .emb.json) and return (avg_face, per_image_details, mean_cos)."""
    valid_paths = [p for p in (source_paths or []) if p]
    if not valid_paths:
        return None, [], 0.0

    faces: List[Face] = []
    used_names: List[str] = []
    for p in valid_paths:
        saved = load_saved_face_embedding(p)
        if saved is not None:
            faces.append(saved)
            used_names.append(os.path.basename(p))
            continue
        img = cv2.imread(p)
        if img is None:
            print(f"[ROOP.FACE-ANALYSER] Warning: failed to read source image: {p}", flush=True)
            continue
        face = get_one_face(img)
        if face is None or not hasattr(face, 'normed_embedding'):
            print(f"[ROOP.FACE-ANALYSER] Warning: no face detected in: {p}", flush=True)
            continue
        faces.append(face)
        used_names.append(os.path.basename(p))

    if not faces:
        return None, [], 0.0
    if len(faces) == 1:
        return faces[0], [{"name": used_names[0], "cosine": 1.0}], 1.0

    normed_embs = numpy.stack([f.normed_embedding.astype(numpy.float32) for f in faces], axis=0)
    mean_emb = numpy.mean(normed_embs, axis=0)
    norm = float(numpy.linalg.norm(mean_emb))
    if norm > 0:
        avg_normed = (mean_emb / norm).astype(numpy.float32)
    else:
        avg_normed = mean_emb.astype(numpy.float32)

    sims = [float(numpy.dot(emb, avg_normed)) for emb in normed_embs]
    mean_cos = float(numpy.mean(sims))
    details = [{"name": name, "cosine": round(s, 4)} for name, s in zip(used_names, sims)]
    sim_summary = ", ".join(f"{name}:{s:.3f}" for name, s in zip(used_names, sims))
    print(
        f"[ROOP.FACE-ANALYSER] Averaged normed_embedding from {len(faces)}/{len(valid_paths)} images "
        f"(mean_cos={mean_cos:.3f} | {sim_summary})",
        flush=True,
    )

    avg_face = insightface.app.common.Face(dict(faces[0]))
    avg_face['embedding'] = avg_normed
    return avg_face, details, mean_cos


def get_average_face(source_paths: List[str]) -> Optional[Face]:
    """Extract faces from one or more source images (or .emb.json) and return an L2-normalized Face."""
    avg_face, _, _ = compute_average_embedding_stats(source_paths)
    return avg_face
