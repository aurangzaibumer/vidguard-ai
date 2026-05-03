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
            error TEXT,
            camera_id TEXT NOT NULL DEFAULT 'uploaded'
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

        CREATE TABLE IF NOT EXISTS detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            frame_id INTEGER NOT NULL,
            label TEXT NOT NULL,
            confidence REAL NOT NULL,
            bbox_json TEXT NOT NULL,
            track_id INTEGER,
            FOREIGN KEY(frame_id) REFERENCES frames(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            video_id TEXT NOT NULL,
            camera_id TEXT NOT NULL,
            track_id INTEGER NOT NULL,
            timestamp_sec REAL NOT NULL,
            object_class TEXT NOT NULL,
            action TEXT NOT NULL,
            confidence REAL NOT NULL,
            severity TEXT NOT NULL,
            clip_path TEXT,
            created_at TEXT NOT NULL,
            description_text TEXT,
            embedding_json TEXT,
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
        CREATE INDEX IF NOT EXISTS idx_detections_frame ON detections(frame_id);
        CREATE INDEX IF NOT EXISTS idx_detections_track ON detections(track_id);
        CREATE INDEX IF NOT EXISTS idx_events_video_ts ON events(video_id, timestamp_sec);
        CREATE INDEX IF NOT EXISTS idx_events_action ON events(action);
        CREATE INDEX IF NOT EXISTS idx_events_severity ON events(severity);
        """
    )
    _ensure_video_columns(con)
    _ensure_events_columns(con)
    con.commit()


def _ensure_video_columns(con: sqlite3.Connection) -> None:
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
    if "camera_id" not in cols:
        alters.append("ALTER TABLE videos ADD COLUMN camera_id TEXT NOT NULL DEFAULT 'uploaded'")

    for sql in alters:
        con.execute(sql)


def _ensure_events_columns(con: sqlite3.Connection) -> None:
    """Ensure detections/events tables exist on older DBs."""
    tables = {r["name"] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    if "detections" not in tables:
        con.execute(
            """
            CREATE TABLE detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                frame_id INTEGER NOT NULL,
                label TEXT NOT NULL,
                confidence REAL NOT NULL,
                bbox_json TEXT NOT NULL,
                track_id INTEGER,
                FOREIGN KEY(frame_id) REFERENCES frames(id) ON DELETE CASCADE
            )
            """
        )
        con.execute("CREATE INDEX IF NOT EXISTS idx_detections_frame ON detections(frame_id)")
        con.execute("CREATE INDEX IF NOT EXISTS idx_detections_track ON detections(track_id)")
    if "events" not in tables:
        con.execute(
            """
            CREATE TABLE events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                video_id TEXT NOT NULL,
                camera_id TEXT NOT NULL,
                track_id INTEGER NOT NULL,
                timestamp_sec REAL NOT NULL,
                object_class TEXT NOT NULL,
                action TEXT NOT NULL,
                confidence REAL NOT NULL,
                severity TEXT NOT NULL,
                clip_path TEXT,
                created_at TEXT NOT NULL,
                description_text TEXT,
                embedding_json TEXT,
                FOREIGN KEY(video_id) REFERENCES videos(id) ON DELETE CASCADE
            )
            """
        )
        con.execute("CREATE INDEX IF NOT EXISTS idx_events_video_ts ON events(video_id, timestamp_sec)")
        con.execute("CREATE INDEX IF NOT EXISTS idx_events_action ON events(action)")
        con.execute("CREATE INDEX IF NOT EXISTS idx_events_severity ON events(severity)")


def insert_video(
    con: sqlite3.Connection,
    *,
    video_id: str,
    filename: str,
    stored_path: str,
    uploaded_at: str,
    camera_id: str = "uploaded",
) -> None:
    con.execute(
        """
        INSERT INTO videos (id, filename, stored_path, uploaded_at, status, processed_frames, total_frames, last_ts_sec, error, camera_id)
        VALUES (?, ?, ?, ?, 'uploaded', 0, NULL, NULL, NULL, ?)
        """,
        (video_id, filename, stored_path, uploaded_at, camera_id),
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
        SELECT id, status, processed_frames, total_frames, last_ts_sec, error, uploaded_at, filename, camera_id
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
) -> int:
    cur = con.execute(
        """
        INSERT INTO frames (video_id, ts_sec, frame_index, frame_path, objects_json)
        VALUES (?, ?, ?, ?, ?)
        """,
        (video_id, ts_sec, frame_index, frame_path, json.dumps(objects, separators=(",", ":"))),
    )
    return int(cur.lastrowid)


def insert_detection(
    con: sqlite3.Connection,
    *,
    frame_id: int,
    label: str,
    confidence: float,
    bbox: list[float],
    track_id: Optional[int] = None,
) -> None:
    con.execute(
        """
        INSERT INTO detections (frame_id, label, confidence, bbox_json, track_id)
        VALUES (?, ?, ?, ?, ?)
        """,
        (frame_id, label, confidence, json.dumps(bbox), track_id),
    )


def insert_event(
    con: sqlite3.Connection,
    *,
    video_id: str,
    camera_id: str,
    track_id: int,
    timestamp_sec: float,
    object_class: str,
    action: str,
    confidence: float,
    severity: str,
    clip_path: Optional[str],
    created_at: str,
    description_text: Optional[str] = None,
    embedding_json: Optional[str] = None,
) -> int:
    cur = con.execute(
        """
        INSERT INTO events (
            video_id, camera_id, track_id, timestamp_sec, object_class, action,
            confidence, severity, clip_path, created_at, description_text, embedding_json
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            video_id,
            camera_id,
            track_id,
            timestamp_sec,
            object_class,
            action,
            confidence,
            severity,
            clip_path,
            created_at,
            description_text,
            embedding_json,
        ),
    )
    return int(cur.lastrowid)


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


def list_events(
    con: sqlite3.Connection,
    video_id: Optional[str] = None,
    *,
    limit: int = 500,
) -> list[dict[str, Any]]:
    if video_id:
        cur = con.execute(
            """
            SELECT * FROM events WHERE video_id = ?
            ORDER BY timestamp_sec ASC
            LIMIT ?
            """,
            (video_id, limit),
        )
    else:
        cur = con.execute(
            """
            SELECT * FROM events ORDER BY created_at DESC LIMIT ?
            """,
            (limit,),
        )
    return cur.fetchall()


def search_events_sql(
    con: sqlite3.Connection,
    *,
    video_id: Optional[str],
    action_like: Optional[str] = None,
    severity_eq: Optional[str] = None,
    object_class_eq: Optional[str] = None,
    limit: int = 200,
) -> list[dict[str, Any]]:
    clauses: list[str] = []
    args: list[Any] = []
    if video_id:
        clauses.append("video_id = ?")
        args.append(video_id)
    if action_like:
        clauses.append("action LIKE ?")
        args.append(f"%{action_like}%")
    if severity_eq:
        clauses.append("severity = ?")
        args.append(severity_eq)
    if object_class_eq:
        clauses.append("object_class = ?")
        args.append(object_class_eq)
    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    args.append(limit)
    cur = con.execute(
        f"SELECT * FROM events {where} ORDER BY timestamp_sec ASC LIMIT ?",
        args,
    )
    return cur.fetchall()


def list_events_with_embeddings(con: sqlite3.Connection, *, limit: int = 2000) -> list[dict[str, Any]]:
    cur = con.execute(
        """
        SELECT id, video_id, camera_id, track_id, timestamp_sec, object_class, action,
               confidence, severity, clip_path, created_at, description_text, embedding_json
        FROM events
        WHERE embedding_json IS NOT NULL AND embedding_json != ''
        ORDER BY created_at DESC
        LIMIT ?
        """,
        (limit,),
    )
    return cur.fetchall()


def update_event_embedding(
    con: sqlite3.Connection,
    *,
    event_id: int,
    embedding_json: str,
    description_text: Optional[str] = None,
) -> None:
    if description_text is not None:
        con.execute(
            "UPDATE events SET embedding_json = ?, description_text = COALESCE(?, description_text) WHERE id = ?",
            (embedding_json, description_text, event_id),
        )
    else:
        con.execute("UPDATE events SET embedding_json = ? WHERE id = ?", (embedding_json, event_id))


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
        event_count = con.execute(
            f"SELECT COUNT(*) AS c FROM events {where}",
            args,
        ).fetchone()["c"]
        violence_events = con.execute(
            f"""
            SELECT COUNT(*) AS c FROM events {where}
            AND severity IN ('high', 'medium')
            AND (action LIKE '%fight%' OR action LIKE '%assault%' OR action LIKE '%violence%'
                 OR action LIKE '%punch%' OR action LIKE '%shoot%' OR action LIKE '%weapon%')
            """,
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
        event_count = con.execute("SELECT COUNT(*) AS c FROM events").fetchone()["c"]
        violence_events = con.execute(
            """
            SELECT COUNT(*) AS c FROM events
            WHERE severity IN ('high', 'medium')
            AND (action LIKE '%fight%' OR action LIKE '%assault%' OR action LIKE '%violence%'
                 OR action LIKE '%punch%' OR action LIKE '%shoot%' OR action LIKE '%weapon%')
            """
        ).fetchone()["c"]

    return {
        "frames_with_person": int(person_frames),
        "frames_with_car": int(car_frames),
        "frames_with_bicycle": int(bicycle_frames),
        "total_vehicles_frames": int(car_frames) + int(bicycle_frames),
        "alert_count": int(alert_count),
        "event_count": int(event_count),
        "violence_event_count": int(violence_events),
    }


def event_timeline_buckets(
    con: sqlite3.Connection,
    *,
    video_id: Optional[str],
    bucket_sec: float = 30.0,
) -> list[dict[str, Any]]:
    """Histogram of events over time for timeline chart."""
    if video_id:
        rows = con.execute(
            "SELECT timestamp_sec FROM events WHERE video_id = ? ORDER BY timestamp_sec ASC",
            (video_id,),
        ).fetchall()
    else:
        rows = con.execute("SELECT timestamp_sec FROM events ORDER BY timestamp_sec ASC").fetchall()
    buckets: dict[int, int] = {}
    for r in rows:
        ts = float(r["timestamp_sec"])
        k = int(ts // bucket_sec) if bucket_sec > 0 else 0
        buckets[k] = buckets.get(k, 0) + 1
    out = [{"bucket_start_sec": i * bucket_sec, "count": c} for i, c in sorted(buckets.items())]
    return out


def object_frequency_from_frames(con: sqlite3.Connection, *, video_id: Optional[str]) -> dict[str, int]:
    """Approximate label counts from frames.objects_json text."""
    where = "WHERE video_id = ?" if video_id else ""
    args: tuple[Any, ...] = (video_id,) if video_id else ()
    counts: dict[str, int] = {}
    for label in ("person", "car", "bicycle"):
        like = f'%\"label\":\"{label}\"%'
        if video_id:
            c = con.execute(
                f"SELECT COUNT(*) AS c FROM frames {where} AND objects_json LIKE ?",
                (video_id, like),
            ).fetchone()["c"]
        else:
            c = con.execute(
                "SELECT COUNT(*) AS c FROM frames WHERE objects_json LIKE ?",
                (like,),
            ).fetchone()["c"]
        counts[label] = int(c)
    return counts
