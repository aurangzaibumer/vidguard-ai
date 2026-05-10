from __future__ import annotations

import json
import os
from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from fastapi import Request

from backend.models.schemas import (
    AlertItem,
    AnalyticsDetailResponse,
    AnalyticsResponse,
    FrameResult,
    PipelineEvent,
    SearchMatch,
    SearchResponse,
    SemanticSearchStubResponse,
    TimelineBucket,
    VideoStatusResponse,
)
from backend.services import db as db_service
from backend.services.query_nlp import cosine_similarity_stub, search_events_natural


router = APIRouter()


def _to_static_url(abs_path: str) -> str:
    p = abs_path.replace("\\", "/")
    marker = "/backend/storage/"
    idx = p.rfind(marker)
    if idx == -1:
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


@router.get("/events", response_model=list[PipelineEvent])
def get_events(request: Request, video_id: Optional[str] = Query(None)) -> list[PipelineEvent]:
    con = request.state.db
    rows = db_service.list_events(con, video_id=video_id)
    out: list[PipelineEvent] = []
    for r in rows:
        clip = r.get("clip_path")
        evidence = _to_static_url(clip) if clip else None
        fname = ""
        if clip:
            fname = clip.replace("\\", "/").split("/")[-1]
        out.append(
            PipelineEvent(
                timestamp=float(r["timestamp_sec"]),
                camera_id=str(r["camera_id"]),
                track_id=int(r["track_id"]),
                object=str(r["object_class"]),
                action=str(r["action"]),
                confidence=float(r["confidence"]),
                alert_level=str(r["severity"]),
                evidence_clip=evidence or fname or None,
                video_id=str(r["video_id"]),
                event_id=int(r["id"]),
            )
        )
    return out


@router.get("/search", response_model=SearchResponse)
def search(
    request: Request,
    query: str = Query(..., description="person | car | bicycle | natural language"),
    video_id: Optional[str] = Query(None),
    mode: str = Query("auto", description="auto | keyword | semantic"),
) -> SearchResponse:
    q = query.strip().lower()
    con = request.state.db

    if mode == "semantic":
        rows = db_service.list_events_with_embeddings(con, limit=500)
        emb_env = os.environ.get("VIDGUARD_QUERY_EMBEDDING_JSON")
        if not emb_env:
            raise HTTPException(status_code=501, detail="Semantic search not configured (VIDGUARD_QUERY_EMBEDDING_JSON)")
        try:
            qvec = json.loads(emb_env)
        except json.JSONDecodeError:
            raise HTTPException(status_code=400, detail="Invalid VIDGUARD_QUERY_EMBEDDING_JSON")
        scored: list[tuple[float, dict]] = []
        for r in rows:
            ej = r.get("embedding_json")
            if not ej:
                continue
            s = cosine_similarity_stub(qvec, ej)
            scored.append((s, r))
        scored.sort(key=lambda x: -x[0])
        matches: list[SearchMatch] = []
        for score, r in scored[:100]:
            if score <= 0:
                continue
            clip = r.get("clip_path") or ""
            frame_hint = clip or ""
            matches.append(
                SearchMatch(
                    video_id=str(r["video_id"]),
                    ts_sec=float(r["timestamp_sec"]),
                    frame_url=_to_static_url(frame_hint) if frame_hint else "",
                    objects=[{"label": "score", "confidence": score}],
                    match_type="event_semantic",
                    action=str(r.get("action")),
                    severity=str(r.get("severity")),
                    evidence_clip=_to_static_url(clip) if clip else None,
                )
            )
        return SearchResponse(query=q, video_id=video_id, mode="semantic", matches=matches)

    legacy = {"person", "car", "bicycle"}
    if q in legacy:
        rows = db_service.search_frames(con, query=q, video_id=video_id)
        matches = []
        for r in rows:
            matches.append(
                SearchMatch(
                    video_id=r["video_id"],
                    ts_sec=float(r["ts_sec"]),
                    frame_url=_to_static_url(r["frame_path"]),
                    objects=json.loads(r["objects_json"]),
                    match_type="frame",
                )
            )
        return SearchResponse(query=q, video_id=video_id, mode="keyword", matches=matches)

    rows, intent = search_events_natural(con, query=query, video_id=video_id)
    matches = []
    for r in rows:
        clip = r.get("clip_path") or r.get("_frame_path")
        fp = str(clip or "")
        matches.append(
            SearchMatch(
                video_id=str(r["video_id"]),
                ts_sec=float(r.get("timestamp_sec", r.get("ts_sec", 0.0))),
                frame_url=_to_static_url(fp) if fp else "",
                objects=[{"intent": intent}],
                match_type="event_nlp",
                action=str(r.get("action", "")) if r.get("action") is not None else None,
                severity=str(r.get("severity", "")) if r.get("severity") is not None else None,
                evidence_clip=_to_static_url(fp) if fp and fp.endswith(".mp4") else None,
            )
        )
    return SearchResponse(query=q, video_id=video_id, mode=f"nlp:{intent}", matches=matches)


@router.get("/semantic-search-status", response_model=SemanticSearchStubResponse)
def semantic_search_status() -> SemanticSearchStubResponse:
    enabled = bool(os.environ.get("VIDGUARD_QUERY_EMBEDDING_JSON"))
    return SemanticSearchStubResponse(
        enabled=enabled,
        detail="Set VIDGUARD_QUERY_EMBEDDING_JSON to a JSON array of floats (query embedding) for stub semantic mode.",
    )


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


@router.get("/analytics/detail", response_model=AnalyticsDetailResponse)
def get_analytics_detail(request: Request, video_id: Optional[str] = Query(None)) -> AnalyticsDetailResponse:
    con = request.state.db
    summary = AnalyticsResponse(video_id=video_id, **db_service.analytics(con, video_id=video_id))
    tl = db_service.event_timeline_buckets(con, video_id=video_id, bucket_sec=30.0)
    obj = db_service.object_frequency_from_frames(con, video_id=video_id)
    return AnalyticsDetailResponse(
        video_id=video_id,
        summary=summary,
        timeline=[TimelineBucket(bucket_start_sec=x["bucket_start_sec"], count=x["count"]) for x in tl],
        object_frequency=obj,
    )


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
