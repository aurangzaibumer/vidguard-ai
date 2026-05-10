from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi import Request

from backend.models.schemas import UploadResponse
from backend.services import db as db_service
from backend.services.paths import StoragePaths


router = APIRouter()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@router.post("/upload-video", response_model=UploadResponse)
async def upload_video(
    request: Request,
    file: UploadFile = File(...),
    camera_id: str = Form("uploaded"),
) -> UploadResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename")

    if not file.filename.lower().endswith(".mp4"):
        raise HTTPException(status_code=400, detail="Only .mp4 supported")

    con = request.state.db
    storage: StoragePaths = request.app.state.storage

    video_id = str(uuid4())
    out_path = storage.videos_dir / f"{video_id}.mp4"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Save file
    # Stream to disk to avoid holding large videos in memory.
    with out_path.open("wb") as f:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)

    cam = (camera_id or "").strip() or "uploaded"
    db_service.insert_video(
        con,
        video_id=video_id,
        filename=file.filename,
        stored_path=str(out_path),
        uploaded_at=_utc_now_iso(),
        camera_id=cam,
    )

    db_service.update_video_status(con, video_id=video_id, status="processing")

    # Spawn a separate worker process so any native crash (torch/opencv) doesn't kill the API server.
    backend_dir = Path(request.app.state.storage.backend_dir).resolve()
    worker_mod = "backend.worker"
    cmd = [
        sys.executable,
        "-m",
        worker_mod,
        "--backend-dir",
        str(backend_dir),
        "--video-id",
        video_id,
        "--video-path",
        str(out_path),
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

    return UploadResponse(
        video_id=video_id,
        status="processing",
        video_url=f"/static/videos/{video_id}.mp4",
    )

