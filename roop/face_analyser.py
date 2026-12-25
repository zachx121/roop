import threading
from typing import Any, Optional, List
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


def get_average_face(source_paths: List[str]) -> Optional[Face]:
    """Extract faces from one or more source images and return an L2-normalized averaged Face."""
    valid_paths = [p for p in (source_paths or []) if p]
    if not valid_paths:
        return None

    if len(valid_paths) == 1:
        img = cv2.imread(valid_paths[0])
        return get_one_face(img) if img is not None else None

    faces: List[Face] = []
    used_names: List[str] = []
    for p in valid_paths:
        img = cv2.imread(p)
        if img is None:
            print(f"[ROOP.FACE-ANALYSER] Warning: failed to read source image: {p}", flush=True)
            continue
        face = get_one_face(img)
        if face is None or not hasattr(face, 'normed_embedding'):
            print(f"[ROOP.FACE-ANALYSER] Warning: no face detected in: {p}", flush=True)
            continue
        faces.append(face)
        used_names.append(p.split('/')[-1])

    if not faces:
        return None
    if len(faces) == 1:
        return faces[0]

    normed_embs = numpy.stack([f.normed_embedding.astype(numpy.float32) for f in faces], axis=0)
    mean_emb = numpy.mean(normed_embs, axis=0)
    norm = float(numpy.linalg.norm(mean_emb))
    if norm > 0:
        avg_normed = (mean_emb / norm).astype(numpy.float32)
    else:
        avg_normed = mean_emb.astype(numpy.float32)

    sims = [float(numpy.dot(emb, avg_normed)) for emb in normed_embs]
    sim_summary = ", ".join(f"{name}:{s:.3f}" for name, s in zip(used_names, sims))
    print(
        f"[ROOP.FACE-ANALYSER] Averaged normed_embedding from {len(faces)}/{len(valid_paths)} images "
        f"(mean_cos={numpy.mean(sims):.3f} | {sim_summary})",
        flush=True,
    )

    # Clone base Face dict and replace embedding with unit-norm averaged vector
    # insightface Face.normed_embedding is a property computing self.embedding / self.embedding_norm
    avg_face = insightface.app.common.Face(dict(faces[0]))
    avg_face['embedding'] = avg_normed
    return avg_face
