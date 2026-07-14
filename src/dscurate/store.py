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
    x REAL, y REAL,                  -- display coords (base + label transform)
    file_deleted INTEGER NOT NULL DEFAULT 0,  -- audio gone, row kept as training anchor
    pred_label TEXT,                 -- classifier prediction (NULL if <2 trainable classes)
    pred_conf REAL                   -- prediction confidence, normalized to [0,1]
);

-- tombstones: sound ids the user discarded outright (no anchor kept), so a
-- later download of the same query doesn't drag them back in.
CREATE TABLE IF NOT EXISTS rejected (
    id INTEGER PRIMARY KEY
);
"""

MIGRATIONS = [
    "ALTER TABLE sounds ADD COLUMN ux REAL",
    "ALTER TABLE sounds ADD COLUMN uy REAL",
    "UPDATE sounds SET ux=x, uy=y WHERE ux IS NULL AND x IS NOT NULL",
    "ALTER TABLE sounds ADD COLUMN file_deleted INTEGER NOT NULL DEFAULT 0",
    "ALTER TABLE sounds ADD COLUMN pred_label TEXT",
    "ALTER TABLE sounds ADD COLUMN pred_conf REAL",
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
            row = self._conn.execute(
                "SELECT COALESCE(SUM(bytes),0) AS b FROM sounds WHERE file_deleted=0"
            ).fetchone()
        return row["b"]

    def all_sounds(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
            "SELECT id, name, username, license, url, duration, filepath, bytes, tags, label, "
            "x, y, file_deleted, pred_label, pred_conf, "
            "embedding IS NOT NULL AS has_embedding FROM sounds ORDER BY id"
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["tags"] = json.loads(d["tags"]) if d["tags"] else []
            d["has_embedding"] = bool(d["has_embedding"])
            d["file_deleted"] = bool(d["file_deleted"])
            out.append(d)
        return out

    def sounds_without_embedding(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
            "SELECT id, filepath FROM sounds WHERE embedding IS NULL AND file_deleted=0 ORDER BY id"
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

    def base_coords(self):
        """All sounds with a base layout position:
        (ids, coords, labels, pred_labels, pred_confs)."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, ux, uy, label, pred_label, pred_conf FROM sounds "
                "WHERE ux IS NOT NULL ORDER BY id"
            ).fetchall()
        ids = [r["id"] for r in rows]
        coords = np.array([[r["ux"], r["uy"]] for r in rows], dtype=np.float64).reshape(-1, 2)
        return (ids, coords, [r["label"] for r in rows],
                [r["pred_label"] for r in rows], [r["pred_conf"] for r in rows])

    def filepaths_for_label(self, label: str) -> list[tuple[int, str, bool]]:
        """(id, filepath, has_embedding) for every sound with this label."""
        with self._lock:
            rows = self._conn.execute(
            "SELECT id, filepath, embedding IS NOT NULL AS has_emb FROM sounds "
            "WHERE label=? AND file_deleted=0", (label,)
        ).fetchall()
        return [(r["id"], r["filepath"], bool(r["has_emb"])) for r in rows]

    def filepaths_for_ids(self, ids: list[int]) -> list[tuple[int, str, str | None, bool]]:
        """(id, filepath, label, has_embedding) for each id that still exists."""
        if not ids:
            return []
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, filepath, label, embedding IS NOT NULL AS has_emb FROM sounds "
                f"WHERE id IN ({','.join('?' * len(ids))})", ids
            ).fetchall()
        return [(r["id"], r["filepath"], r["label"], bool(r["has_emb"])) for r in rows]

    def mark_files_deleted(self, ids: list[int]):
        with self._lock:
            self._conn.executemany(
                "UPDATE sounds SET file_deleted=1 WHERE id=?", [(i,) for i in ids]
            )
            self._conn.commit()

    def set_predictions(self, ids: list[int], preds: list[tuple[str | None, float | None]]):
        with self._lock:
            self._conn.executemany(
                "UPDATE sounds SET pred_label=?, pred_conf=? WHERE id=?",
                [(p, c, i) for i, (p, c) in zip(ids, preds)],
            )
            self._conn.commit()

    def audition_candidates(self, max_conf: float) -> list[dict]:
        """Unlabeled sounds with a file whose prediction is less confident
        than max_conf (or missing entirely), least confident first. Sounds
        without a prediction sort last: when a classifier exists they are the
        not-yet-embedded ones, which can't be auditioned from the map yet."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, filepath FROM sounds WHERE label IS NULL AND file_deleted=0 "
                "AND (pred_conf IS NULL OR pred_conf < ?) "
                "ORDER BY pred_conf IS NULL, pred_conf, id", (max_conf,)
            ).fetchall()
        return [dict(r) for r in rows]

    def filepath(self, sound_id: int) -> str | None:
        with self._lock:
            row = self._conn.execute("SELECT filepath FROM sounds WHERE id=?", (sound_id,)).fetchone()
        return row["filepath"] if row else None

    def delete_sounds(self, ids: list[int]):
        with self._lock:
            self._conn.executemany("DELETE FROM sounds WHERE id=?", [(i,) for i in ids])
            self._conn.commit()

    def reject_sounds(self, ids: list[int]):
        """Tombstone these sound ids so future downloads skip them."""
        with self._lock:
            self._conn.executemany(
                "INSERT OR IGNORE INTO rejected (id) VALUES (?)", [(i,) for i in ids]
            )
            self._conn.commit()

    def is_rejected(self, sound_id: int) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM rejected WHERE id=?", (sound_id,)
            ).fetchone()
        return row is not None
