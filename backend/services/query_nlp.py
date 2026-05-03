from __future__ import annotations

import math
import re
from typing import Any, Optional

from backend.services import db as db_service


def search_events_natural(
    con,
    *,
    query: str,
    video_id: Optional[str],
    limit: int = 100,
) -> tuple[list[dict[str, Any]], str]:
    """
    Map free-text queries to SQL filters on ``events`` (+ simple frame rules).
    Returns (rows, resolved_intent_description).
    """
    q = query.strip().lower()
    if not q:
        return [], "empty"

    # Violence / suspicious activity
    if any(
        w in q
        for w in (
            "violent",
            "violence",
            "fight",
            "fighting",
            "attack",
            "assault",
            "weapon",
            "shoot",
            "suspicious",
        )
    ):
        rows = db_service.search_events_sql(
            con,
            video_id=video_id,
            action_like=None,
            severity_eq=None,
            limit=limit * 3,
        )
        violent = [
            r
            for r in rows
            if str(r.get("severity")) in ("high", "medium")
            or any(
                x in str(r.get("action", "")).lower()
                for x in ("fight", "punch", "shoot", "kick", "box", "gun", "violence")
            )
        ]
        return violent[:limit], "violent_or_high_severity_events"

    if "crowd" in q or "many people" in q:
        like_crowd = "%crowd%"
        if video_id:
            cur = con.execute(
                """
                SELECT video_id, ts_sec, frame_path, reason, created_at FROM alerts
                WHERE video_id = ? AND reason LIKE ?
                ORDER BY ts_sec ASC LIMIT ?
                """,
                (video_id, like_crowd, limit),
            )
        else:
            cur = con.execute(
                """
                SELECT video_id, ts_sec, frame_path, reason, created_at FROM alerts
                WHERE reason LIKE ?
                ORDER BY ts_sec ASC LIMIT ?
                """,
                (like_crowd, limit),
            )
        # Represent as pseudo-events shape for caller conversion
        pseudo = []
        for r in cur.fetchall():
            pseudo.append(
                {
                    "id": -1,
                    "video_id": r["video_id"],
                    "camera_id": "",
                    "track_id": -1,
                    "timestamp_sec": float(r["ts_sec"]),
                    "object_class": "person",
                    "action": "crowd",
                    "confidence": 1.0,
                    "severity": "medium",
                    "clip_path": None,
                    "created_at": r["created_at"],
                    "description_text": r["reason"],
                    "embedding_json": None,
                    "_frame_path": r["frame_path"],
                }
            )
        return pseudo, "crowd_alerts"

    if "car" in q and ("person" in q or "people" in q or "near" in q):
        rows = db_service.search_frames(con, query="car", video_id=video_id, limit=limit)
        both = []
        for r in rows:
            ojson = r.get("objects_json") or ""
            if '"label":"person"' in ojson:
                both.append(r)
        # Adapt frame rows - caller handles
        return [
            {
                "id": -2,
                "video_id": r["video_id"],
                "camera_id": "",
                "track_id": -1,
                "timestamp_sec": float(r["ts_sec"]),
                "object_class": "scene",
                "action": "car_near_person",
                "confidence": 1.0,
                "severity": "low",
                "clip_path": None,
                "created_at": "",
                "description_text": "car+person co-occurrence frame",
                "embedding_json": None,
                "_frame_path": r["frame_path"],
            }
            for r in both
        ], "cars_near_people_frames"

    if "night" in q or "dark" in q:
        # Without timestamps metadata, interpret as low-light heuristic not available — match nothing usefully.
        return [], "night_requires_metadata_stub"

    # Default: substring match on action / description_text
    like = f"%{re.sub(r'[^a-z0-9 ]+', '', q).strip()}%"
    if len(like) < 3:
        like = f"%{q}%"
    cur = con.execute(
        """
        SELECT * FROM events
        WHERE (? IS NULL OR video_id = ?)
        AND (LOWER(action) LIKE ? OR LOWER(IFNULL(description_text,'')) LIKE ?)
        ORDER BY timestamp_sec ASC
        LIMIT ?
        """,
        (video_id, video_id, like, like, limit),
    )
    rows = cur.fetchall()
    return rows, "action_description_substring"


def cosine_similarity_stub(
    query_embedding: list[float],
    stored_json: str,
) -> float:
    """If embeddings stored as JSON array, return cosine similarity."""
    import json

    try:
        vec = json.loads(stored_json)
        if not vec or not query_embedding:
            return 0.0
        a = query_embedding
        b = [float(x) for x in vec]
        if len(a) != len(b):
            return 0.0
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(y * y for y in b))
        if na == 0 or nb == 0:
            return 0.0
        return dot / (na * nb)
    except Exception:
        return 0.0
