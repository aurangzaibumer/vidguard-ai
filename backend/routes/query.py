from __future__ import annotations

import json
from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from fastapi import Request

from backend.models.schemas import AlertItem, AnalyticsResponse, FrameResult, SearchResponse, VideoStatusResponse
from backend.services import db as db_service


router = APIRouter()


def _to_static_url(abs_path: str) -> str:
    # We store absolute paths in DB, but static mounting is /static rooted at backend/storage.
    # Convert ".../backend/storage/frames/ויד/{frame}.jpg" -> "/static/frames/vid/{frame}.jpg"
    p = abs_path.replace("\\", "/")
    marker = "/backend/storage/"
    idx = p.rfind(marker)
    if idx == -1:
        # fallback: try "storage/" marker
        marker2 = "/storage/"
        idx2 = p.rfind(marker2)
        if idx2 == -1:
            return p
        return "/static/" + p[idx2 + len(marker2) :]
    return "/static/" + p[idx + len(marker) :]


@router.get("/results/{video_id}", response_model=list[FrameResult])
def get_results(request: Request, video_id: str) -> list[FrameResult]:
    con = request.state.db

    v = db_service.get_video(con, video_id)
    if not v:
        raise HTTPException(status_code=404, detail="video_id not found")

    rows = db_service.list_frames(con, video_id)
    out: list[FrameResult] = []
    for r in rows:
        objs = json.loads(r["objects_json"])
        out.append(
            FrameResult(
                ts_sec=float(r["ts_sec"]),
                objects=objs,
                frame_url=_to_static_url(r["frame_path"]),
            )
        )
    return out


@router.get("/search", response_model=SearchResponse)
def search(
    request: Request,
    query: str = Query(..., description="person | car | bicycle"),
    video_id: Optional[str] = Query(None),
) -> SearchResponse:
    q = query.strip().lower()
    if q not in ("person", "car", "bicycle"):
        raise HTTPException(status_code=400, detail="query must be person|car|bicycle")

    con = request.state.db

    rows = db_service.search_frames(con, query=q, video_id=video_id)
    matches = []
    for r in rows:
        matches.append(
            {
                "video_id": r["video_id"],
                "ts_sec": float(r["ts_sec"]),
                "frame_url": _to_static_url(r["frame_path"]),
                "objects": json.loads(r["objects_json"]),
            }
        )

    return SearchResponse(query=q, video_id=video_id, matches=matches)


@router.get("/alerts", response_model=list[AlertItem])
def get_alerts(request: Request, video_id: Optional[str] = Query(None)) -> list[AlertItem]:
    con = request.state.db
    rows = db_service.list_alerts(con, video_id=video_id)
    out: list[AlertItem] = []
    for r in rows:
        out.append(
            AlertItem(
                id=int(r["id"]),
                video_id=r["video_id"],
                ts_sec=float(r["ts_sec"]),
                reason=r["reason"],
                frame_url=_to_static_url(r["frame_path"]),
                created_at=r["created_at"],
            )
        )
    return out


@router.get("/analytics", response_model=AnalyticsResponse)
def get_analytics(request: Request, video_id: Optional[str] = Query(None)) -> AnalyticsResponse:
    con = request.state.db
    a = db_service.analytics(con, video_id=video_id)
    return AnalyticsResponse(video_id=video_id, **a)


@router.get("/status", response_model=VideoStatusResponse)
def get_status(request: Request, video_id: str = Query(...)) -> VideoStatusResponse:
    con = request.state.db
    v = db_service.get_video_status(con, video_id)
    if not v:
        raise HTTPException(status_code=404, detail="video_id not found")
    return VideoStatusResponse(
        video_id=v["id"],
        status=v.get("status") or "unknown",
        processed_frames=int(v.get("processed_frames") or 0),
        total_frames=v.get("total_frames"),
        last_ts_sec=v.get("last_ts_sec"),
        error=v.get("error"),
    )

