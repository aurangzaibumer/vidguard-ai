import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional


DB_FILENAME = "db.sqlite"


@dataclass(frozen=True)
class DbPaths:
    backend_dir: Path

    @property
    def db_path(self) -> Path:
        return self.backend_dir / DB_FILENAME


def _dict_factory(cursor: sqlite3.Cursor, row: tuple[Any, ...]) -> dict[str, Any]:
    d: dict[str, Any] = {}
    for idx, col in enumerate(cursor.description):
        d[col[0]] = row[idx]
    return d


def connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db_path), check_same_thread=False)
    con.row_factory = _dict_factory
    con.execute("PRAGMA journal_mode=WAL;")
    con.execute("PRAGMA foreign_keys=ON;")
    return con


def init_db(con: sqlite3.Connection) -> None:
    con.executescript(
        """
        CREATE TABLE IF NOT EXISTS videos (
            id TEXT PRIMARY KEY,
            filename TEXT NOT NULL,
            stored_path TEXT NOT NULL,
            uploaded_at TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'uploaded',
            processed_frames INTEGER NOT NULL DEFAULT 0,
            total_frames INTEGER,
            last_ts_sec REAL,
            error TEXT
        );

        CREATE TABLE IF NOT EXISTS frames (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            video_id TEXT NOT NULL,
            ts_sec REAL NOT NULL,
            frame_index INTEGER NOT NULL,
            frame_path TEXT NOT NULL,
            objects_json TEXT NOT NULL,
            FOREIGN KEY(video_id) REFERENCES videos(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            video_id TEXT NOT NULL,
            ts_sec REAL NOT NULL,
            reason TEXT NOT NULL,
            frame_path TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY(video_id) REFERENCES videos(id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_frames_video_ts ON frames(video_id, ts_sec);
        CREATE INDEX IF NOT EXISTS idx_alerts_video_ts ON alerts(video_id, ts_sec);
        """
    )
    _ensure_video_columns(con)
    con.commit()


def _ensure_video_columns(con: sqlite3.Connection) -> None:
    # Lightweight migration for existing DBs created before status/progress columns existed.
    cols = {r["name"] for r in con.execute("PRAGMA table_info(videos)").fetchall()}
    alters: list[str] = []
    if "status" not in cols:
        alters.append("ALTER TABLE videos ADD COLUMN status TEXT NOT NULL DEFAULT 'uploaded'")
    if "processed_frames" not in cols:
        alters.append("ALTER TABLE videos ADD COLUMN processed_frames INTEGER NOT NULL DEFAULT 0")
    if "total_frames" not in cols:
        alters.append("ALTER TABLE videos ADD COLUMN total_frames INTEGER")
    if "last_ts_sec" not in cols:
        alters.append("ALTER TABLE videos ADD COLUMN last_ts_sec REAL")
    if "error" not in cols:
        alters.append("ALTER TABLE videos ADD COLUMN error TEXT")

    for sql in alters:
        con.execute(sql)


def insert_video(
    con: sqlite3.Connection,
    *,
    video_id: str,
    filename: str,
    stored_path: str,
    uploaded_at: str,
) -> None:
    con.execute(
        """
        INSERT INTO videos (id, filename, stored_path, uploaded_at, status, processed_frames, total_frames, last_ts_sec, error)
        VALUES (?, ?, ?, ?, 'uploaded', 0, NULL, NULL, NULL)
        """,
        (video_id, filename, stored_path, uploaded_at),
    )
    con.commit()


def update_video_status(
    con: sqlite3.Connection,
    *,
    video_id: str,
    status: str,
    error: Optional[str] = None,
    total_frames: Optional[int] = None,
) -> None:
    con.execute(
        """
        UPDATE videos
        SET status = ?,
            error = COALESCE(?, error),
            total_frames = COALESCE(?, total_frames)
        WHERE id = ?
        """,
        (status, error, total_frames, video_id),
    )
    con.commit()


def update_video_progress(
    con: sqlite3.Connection,
    *,
    video_id: str,
    processed_frames: int,
    total_frames: Optional[int] = None,
    last_ts_sec: Optional[float] = None,
) -> None:
    con.execute(
        """
        UPDATE videos
        SET processed_frames = ?,
            total_frames = COALESCE(?, total_frames),
            last_ts_sec = COALESCE(?, last_ts_sec)
        WHERE id = ?
        """,
        (processed_frames, total_frames, last_ts_sec, video_id),
    )


def get_video_status(con: sqlite3.Connection, video_id: str) -> Optional[dict[str, Any]]:
    cur = con.execute(
        """
        SELECT id, status, processed_frames, total_frames, last_ts_sec, error, uploaded_at, filename
        FROM videos
        WHERE id = ?
        """,
        (video_id,),
    )
    return cur.fetchone()


def insert_frame(
    con: sqlite3.Connection,
    *,
    video_id: str,
    ts_sec: float,
    frame_index: int,
    frame_path: str,
    objects: list[dict[str, Any]],
) -> None:
    con.execute(
        """
        INSERT INTO frames (video_id, ts_sec, frame_index, frame_path, objects_json)
        VALUES (?, ?, ?, ?, ?)
        """,
        (video_id, ts_sec, frame_index, frame_path, json.dumps(objects, separators=(",", ":"))),
    )


def insert_alert(
    con: sqlite3.Connection,
    *,
    video_id: str,
    ts_sec: float,
    reason: str,
    frame_path: str,
    created_at: str,
) -> None:
    con.execute(
        """
        INSERT INTO alerts (video_id, ts_sec, reason, frame_path, created_at)
        VALUES (?, ?, ?, ?, ?)
        """,
        (video_id, ts_sec, reason, frame_path, created_at),
    )


def commit(con: sqlite3.Connection) -> None:
    con.commit()


def get_video(con: sqlite3.Connection, video_id: str) -> Optional[dict[str, Any]]:
    cur = con.execute("SELECT * FROM videos WHERE id = ?", (video_id,))
    return cur.fetchone()


def list_frames(con: sqlite3.Connection, video_id: str) -> list[dict[str, Any]]:
    cur = con.execute(
        "SELECT ts_sec, frame_index, frame_path, objects_json FROM frames WHERE video_id = ? ORDER BY ts_sec ASC",
        (video_id,),
    )
    return cur.fetchall()


def search_frames(
    con: sqlite3.Connection,
    *,
    query: str,
    video_id: Optional[str] = None,
    limit: int = 200,
) -> list[dict[str, Any]]:
    # JSON stored as text; do a simple LIKE for lightweight search.
    like = f'%\"label\":\"{query}\"%'
    if video_id:
        cur = con.execute(
            """
            SELECT video_id, ts_sec, frame_path, objects_json
            FROM frames
            WHERE video_id = ? AND objects_json LIKE ?
            ORDER BY ts_sec ASC
            LIMIT ?
            """,
            (video_id, like, limit),
        )
    else:
        cur = con.execute(
            """
            SELECT video_id, ts_sec, frame_path, objects_json
            FROM frames
            WHERE objects_json LIKE ?
            ORDER BY video_id ASC, ts_sec ASC
            LIMIT ?
            """,
            (like, limit),
        )
    return cur.fetchall()


def list_alerts(con: sqlite3.Connection, video_id: Optional[str] = None) -> list[dict[str, Any]]:
    if video_id:
        cur = con.execute(
            "SELECT * FROM alerts WHERE video_id = ? ORDER BY ts_sec ASC",
            (video_id,),
        )
    else:
        cur = con.execute("SELECT * FROM alerts ORDER BY created_at DESC")
    return cur.fetchall()


def analytics(con: sqlite3.Connection, video_id: Optional[str] = None) -> dict[str, int]:
    where = "WHERE video_id = ?" if video_id else ""
    args: tuple[Any, ...] = (video_id,) if video_id else ()

    # Persons/vehicles are derived by scanning objects_json text; keep it simple (no JSON1 requirement).
    person_like = '%"label":"person"%'
    car_like = '%"label":"car"%'
    bicycle_like = '%"label":"bicycle"%'

    if video_id:
        person_frames = con.execute(
            f"SELECT COUNT(*) AS c FROM frames {where} AND objects_json LIKE ?",
            (video_id, person_like),
        ).fetchone()["c"]
        car_frames = con.execute(
            f"SELECT COUNT(*) AS c FROM frames {where} AND objects_json LIKE ?",
            (video_id, car_like),
        ).fetchone()["c"]
        bicycle_frames = con.execute(
            f"SELECT COUNT(*) AS c FROM frames {where} AND objects_json LIKE ?",
            (video_id, bicycle_like),
        ).fetchone()["c"]
        alert_count = con.execute(
            f"SELECT COUNT(*) AS c FROM alerts {where}",
            args,
        ).fetchone()["c"]
    else:
        person_frames = con.execute(
            "SELECT COUNT(*) AS c FROM frames WHERE objects_json LIKE ?",
            (person_like,),
        ).fetchone()["c"]
        car_frames = con.execute(
            "SELECT COUNT(*) AS c FROM frames WHERE objects_json LIKE ?",
            (car_like,),
        ).fetchone()["c"]
        bicycle_frames = con.execute(
            "SELECT COUNT(*) AS c FROM frames WHERE objects_json LIKE ?",
            (bicycle_like,),
        ).fetchone()["c"]
        alert_count = con.execute("SELECT COUNT(*) AS c FROM alerts").fetchone()["c"]

    return {
        "frames_with_person": int(person_frames),
        "frames_with_car": int(car_frames),
        "frames_with_bicycle": int(bicycle_frames),
        "total_vehicles_frames": int(car_frames) + int(bicycle_frames),
        "alert_count": int(alert_count),
    }

