from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request

from backend.models.schemas import LiveStartRequest, LiveStartResponse
from backend.services import db as db_service
from backend.services.paths import StoragePaths


router = APIRouter()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@router.post("/live/start", response_model=LiveStartResponse)
def start_live(request: Request, body: LiveStartRequest) -> LiveStartResponse:
    url = (body.rtsp_url or "").strip()
    if not url.lower().startswith("rtsp://"):
        raise HTTPException(status_code=400, detail="rtsp_url must start with rtsp://")

    con = request.state.db
    storage: StoragePaths = request.app.state.storage

    session_id = str(uuid4())
    marker = storage.videos_dir / f"{session_id}_rtsp.url"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(url, encoding="utf-8")

    cam = (body.camera_id or "").strip() or "live_cam"

    db_service.insert_video(
        con,
        video_id=session_id,
        filename="live_rtsp.stream",
        stored_path=str(marker),
        uploaded_at=_utc_now_iso(),
        camera_id=cam,
    )
    db_service.update_video_status(con, video_id=session_id, status="processing")

    backend_dir = Path(storage.backend_dir).resolve()
    cmd = [
        sys.executable,
        "-m",
        "backend.live_worker",
        "--backend-dir",
        str(backend_dir),
        "--video-id",
        session_id,
        "--rtsp-url",
        url,
        "--camera-id",
        cam,
    ]
    env = os.environ.copy()
    subprocess.Popen(
        cmd,
        cwd=str(backend_dir.parent),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )

    return LiveStartResponse(
        session_id=session_id,
        status="processing",
        message="Live worker spawned. Poll GET /status?video_id=<session_id>. Use VIDGUARD_LIVE_MAX_FRAMES to cap CPU load.",
    )
