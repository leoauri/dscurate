"""SQLite-backed store for sounds, embeddings, labels, and layout coordinates."""

import json
import sqlite3
import threading
from pathlib import Path

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS sounds (
    id INTEGER PRIMARY KEY,          -- freesound sound id
    name TEXT NOT NULL,
    username TEXT,
    license TEXT,
    url TEXT,
    duration REAL,
    filepath TEXT NOT NULL,          -- relative to audio dir
    bytes INTEGER NOT NULL,
    tags TEXT,                       -- json list
    label TEXT,                      -- user-assigned class, NULL = unlabeled
    embedding BLOB,                  -- float32 vector, NULL until computed
    emb_dim INTEGER,
    ux REAL, uy REAL,                -- base 2d layout (UMAP, label-independent)
    x REAL, y REAL                   -- display coords (base + label transform)
);
"""

MIGRATIONS = [
    "ALTER TABLE sounds ADD COLUMN ux REAL",
    "ALTER TABLE sounds ADD COLUMN uy REAL",
    "UPDATE sounds SET ux=x, uy=y WHERE ux IS NULL AND x IS NOT NULL",
]


class Store:
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(SCHEMA)
        for stmt in MIGRATIONS:
            try:
                self._conn.execute(stmt)
            except sqlite3.OperationalError:
                pass  # column already exists
        self._conn.commit()

    def add_sound(self, meta: dict, filepath: str, nbytes: int):
        with self._lock:
            self._conn.execute(
                """INSERT OR REPLACE INTO sounds
                   (id, name, username, license, url, duration, filepath, bytes, tags)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                (
                    meta["id"], meta["name"], meta.get("username"),
                    meta.get("license"), meta.get("url"), meta.get("duration"),
                    filepath, nbytes, json.dumps(meta.get("tags", [])),
                ),
            )
            self._conn.commit()

    def has_sound(self, sound_id: int) -> bool:
        with self._lock:
            row = self._conn.execute("SELECT 1 FROM sounds WHERE id=?", (sound_id,)).fetchone()
        return row is not None

    def total_bytes(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COALESCE(SUM(bytes),0) AS b FROM sounds").fetchone()
        return row["b"]

    def all_sounds(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
            "SELECT id, name, username, license, url, duration, filepath, bytes, tags, label, "
            "x, y, embedding IS NOT NULL AS has_embedding FROM sounds ORDER BY id"
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["tags"] = json.loads(d["tags"]) if d["tags"] else []
            d["has_embedding"] = bool(d["has_embedding"])
            out.append(d)
        return out

    def sounds_without_embedding(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
            "SELECT id, filepath FROM sounds WHERE embedding IS NULL ORDER BY id"
        ).fetchall()
        return [dict(r) for r in rows]

    def set_embedding(self, sound_id: int, vec: np.ndarray):
        vec = np.asarray(vec, dtype=np.float32)
        with self._lock:
            self._conn.execute(
                "UPDATE sounds SET embedding=?, emb_dim=? WHERE id=?",
                (vec.tobytes(), vec.shape[0], sound_id),
            )
            self._conn.commit()

    def embeddings(self) -> tuple[list[int], np.ndarray]:
        """All sounds that have an embedding, as (ids, matrix)."""
        with self._lock:
            rows = self._conn.execute(
            "SELECT id, embedding, emb_dim FROM sounds WHERE embedding IS NOT NULL ORDER BY id"
        ).fetchall()
        if not rows:
            return [], np.zeros((0, 0), dtype=np.float32)
        ids = [r["id"] for r in rows]
        mat = np.stack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
        return ids, mat

    def labels_for(self, ids: list[int]) -> list[str | None]:
        with self._lock:
            rows = self._conn.execute(
            f"SELECT id, label FROM sounds WHERE id IN ({','.join('?' * len(ids))})", ids
        ).fetchall()
        by_id = {r["id"]: r["label"] for r in rows}
        return [by_id.get(i) for i in ids]

    def set_labels(self, ids: list[int], label: str | None):
        with self._lock:
            self._conn.executemany(
                "UPDATE sounds SET label=? WHERE id=?", [(label, i) for i in ids]
            )
            self._conn.commit()

    def set_base_coords(self, ids: list[int], coords: np.ndarray):
        with self._lock:
            self._conn.executemany(
                "UPDATE sounds SET ux=?, uy=? WHERE id=?",
                [(float(coords[i, 0]), float(coords[i, 1]), sid) for i, sid in enumerate(ids)],
            )
            self._conn.commit()

    def set_display_coords(self, ids: list[int], coords: np.ndarray):
        with self._lock:
            self._conn.executemany(
                "UPDATE sounds SET x=?, y=? WHERE id=?",
                [(float(coords[i, 0]), float(coords[i, 1]), sid) for i, sid in enumerate(ids)],
            )
            self._conn.commit()

    def base_coords(self) -> tuple[list[int], np.ndarray, list[str | None]]:
        """All sounds with a base layout position: (ids, coords, labels)."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, ux, uy, label FROM sounds WHERE ux IS NOT NULL ORDER BY id"
            ).fetchall()
        ids = [r["id"] for r in rows]
        coords = np.array([[r["ux"], r["uy"]] for r in rows], dtype=np.float64).reshape(-1, 2)
        return ids, coords, [r["label"] for r in rows]

    def filepaths_for_label(self, label: str) -> list[tuple[int, str]]:
        with self._lock:
            rows = self._conn.execute(
            "SELECT id, filepath FROM sounds WHERE label=?", (label,)
        ).fetchall()
        return [(r["id"], r["filepath"]) for r in rows]

    def filepath(self, sound_id: int) -> str | None:
        with self._lock:
            row = self._conn.execute("SELECT filepath FROM sounds WHERE id=?", (sound_id,)).fetchone()
        return row["filepath"] if row else None

    def delete_sounds(self, ids: list[int]):
        with self._lock:
            self._conn.executemany("DELETE FROM sounds WHERE id=?", [(i,) for i in ids])
            self._conn.commit()
