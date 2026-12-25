"""SQLite-backed real-time MD5 & SHA-256 asset index for deduplication and instant upload."""
import hashlib
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

HASH_CHUNK_SIZE = 1024 * 1024  # 1 MB streaming chunks


def compute_file_hashes(file_path: str) -> Tuple[str, str]:
    """Single-pass streaming MD5 and SHA-256 computation."""
    h_md5 = hashlib.md5()
    h_sha256 = hashlib.sha256()
    with open(file_path, "rb") as fp:
        while True:
            buf = fp.read(HASH_CHUNK_SIZE)
            if not buf:
                break
            h_md5.update(buf)
            h_sha256.update(buf)
    return h_md5.hexdigest(), h_sha256.hexdigest()


class AssetHashDB:
    def __init__(self, db_path: str):
        self.db_path = db_path
        self._lock = threading.Lock()
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        # DELETE journal mode is safe on both local SSD and Google Drive FUSE
        conn.execute("PRAGMA journal_mode=DELETE;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS file_hashes (
                        abs_path   TEXT PRIMARY KEY,
                        category   TEXT NOT NULL,
                        rel_path   TEXT NOT NULL,
                        md5        TEXT NOT NULL,
                        sha256     TEXT NOT NULL,
                        size_bytes INTEGER NOT NULL,
                        mtime      REAL NOT NULL,
                        updated_at REAL NOT NULL
                    )
                    """
                )
                conn.execute("CREATE INDEX IF NOT EXISTS idx_file_hashes_md5 ON file_hashes(md5)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_file_hashes_sha256 ON file_hashes(sha256)")
                conn.commit()

    def register_file(
        self,
        abs_path: str,
        category: str,
        base_dir: str,
        md5: Optional[str] = None,
        sha256: Optional[str] = None,
    ) -> Optional[Dict]:
        abs_p = os.path.abspath(abs_path)
        if not os.path.isfile(abs_p):
            return None
        try:
            st = os.stat(abs_p)
        except OSError:
            return None

        rel_p = os.path.relpath(abs_p, base_dir).replace("\\", "/")
        if not md5 or not sha256:
            with self._lock:
                with self._connect() as conn:
                    row = conn.execute(
                        "SELECT md5, sha256, size_bytes, mtime FROM file_hashes WHERE abs_path = ?",
                        (abs_p,),
                    ).fetchone()
            if row and row[2] == st.st_size and abs(row[3] - st.st_mtime) < 1e-3:
                return {
                    "abs_path": abs_p,
                    "rel_path": rel_p,
                    "category": category,
                    "md5": row[0],
                    "sha256": row[1],
                    "size_bytes": st.st_size,
                }
            md5, sha256 = compute_file_hashes(abs_p)

        now = time.time()
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO file_hashes (abs_path, category, rel_path, md5, sha256, size_bytes, mtime, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(abs_path) DO UPDATE SET
                        category=excluded.category,
                        rel_path=excluded.rel_path,
                        md5=excluded.md5,
                        sha256=excluded.sha256,
                        size_bytes=excluded.size_bytes,
                        mtime=excluded.mtime,
                        updated_at=excluded.updated_at
                    """,
                    (abs_p, category, rel_p, md5, sha256, st.st_size, st.st_mtime, now),
                )
                conn.commit()
        return {
            "abs_path": abs_p,
            "rel_path": rel_p,
            "category": category,
            "md5": md5,
            "sha256": sha256,
            "size_bytes": st.st_size,
        }

    def find_by_hash(
        self,
        md5: Optional[str] = None,
        sha256: Optional[str] = None,
        categories: Optional[Iterable[str]] = None,
    ) -> Optional[Dict]:
        if not md5 and not sha256:
            return None
        col = "sha256" if sha256 else "md5"
        val = (sha256 or md5 or "").strip().lower()
        cat_list = list(categories) if categories else None

        with self._lock:
            with self._connect() as conn:
                if cat_list:
                    placeholders = ",".join("?" for _ in cat_list)
                    rows = conn.execute(
                        f"SELECT abs_path, category, rel_path, md5, sha256, size_bytes FROM file_hashes "
                        f"WHERE {col} = ? AND category IN ({placeholders}) ORDER BY updated_at DESC",
                        (val, *cat_list),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        f"SELECT abs_path, category, rel_path, md5, sha256, size_bytes FROM file_hashes "
                        f"WHERE {col} = ? ORDER BY updated_at DESC",
                        (val,),
                    ).fetchall()

        stale_paths: List[str] = []
        found = None
        for r in rows:
            if os.path.isfile(r[0]):
                found = {
                    "abs_path": r[0],
                    "category": r[1],
                    "rel_path": r[2],
                    "md5": r[3],
                    "sha256": r[4],
                    "size_bytes": r[5],
                }
                break
            stale_paths.append(r[0])

        if stale_paths:
            with self._lock:
                with self._connect() as conn:
                    conn.executemany("DELETE FROM file_hashes WHERE abs_path = ?", [(p,) for p in stale_paths])
                    conn.commit()
        return found

    def remove_file(self, abs_path: str) -> None:
        abs_p = os.path.abspath(abs_path)
        with self._lock:
            with self._connect() as conn:
                conn.execute("DELETE FROM file_hashes WHERE abs_path = ?", (abs_p,))
                conn.commit()

    def move_file(self, old_path: str, new_path: str, category: str, base_dir: str) -> None:
        old_p = os.path.abspath(old_path)
        new_p = os.path.abspath(new_path)
        if old_p == new_p:
            return
        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT md5, sha256 FROM file_hashes WHERE abs_path = ?",
                    (old_p,),
                ).fetchone()
                conn.execute("DELETE FROM file_hashes WHERE abs_path = ?", (old_p,))
                conn.commit()
        md5, sha256 = (row[0], row[1]) if row else (None, None)
        self.register_file(new_p, category, base_dir, md5=md5, sha256=sha256)

    def sync_directories(self, roots: Dict[str, str], allowed_exts: Iterable[str]) -> Dict[str, int]:
        """Incrementally index all files under roots and prune deleted entries."""
        exts = {e.lower() for e in allowed_exts}
        seen_paths = set()
        indexed = 0
        reused = 0

        # Load existing metadata snapshot to avoid unnecessary re-hashing
        with self._lock:
            with self._connect() as conn:
                existing = {
                    r[0]: (r[1], r[2])
                    for r in conn.execute("SELECT abs_path, size_bytes, mtime FROM file_hashes").fetchall()
                }

        for category, base_dir in roots.items():
            if not os.path.isdir(base_dir):
                continue
            for root, dirs, files in os.walk(base_dir):
                dirs[:] = [d for d in dirs if not d.startswith(".") and d != "temp"]
                for fname in files:
                    if fname.startswith("."):
                        continue
                    if Path(fname).suffix.lower() not in exts:
                        continue
                    abs_p = os.path.abspath(os.path.join(root, fname))
                    seen_paths.add(abs_p)
                    try:
                        st = os.stat(abs_p)
                    except OSError:
                        continue
                    prev = existing.get(abs_p)
                    if prev and prev[0] == st.st_size and abs(prev[1] - st.st_mtime) < 1e-3:
                        reused += 1
                        continue
                    self.register_file(abs_p, category, base_dir)
                    indexed += 1

        # Prune records whose files no longer exist
        pruned = 0
        stale = [p for p in existing.keys() if p not in seen_paths and not os.path.isfile(p)]
        if stale:
            with self._lock:
                with self._connect() as conn:
                    conn.executemany("DELETE FROM file_hashes WHERE abs_path = ?", [(p,) for p in stale])
                    conn.commit()
            pruned = len(stale)

        return {"indexed": indexed, "reused": reused, "pruned": pruned, "total": len(seen_paths)}

    def count_files(self) -> int:
        with self._lock:
            with self._connect() as conn:
                row = conn.execute("SELECT COUNT(*) FROM file_hashes").fetchone()
        return int(row[0]) if row else 0
