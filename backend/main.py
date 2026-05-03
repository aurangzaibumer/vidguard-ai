from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from backend.routes.live import router as live_router
from backend.routes.query import router as query_router
from backend.routes.upload import router as upload_router
from backend.services import db as db_service
from backend.services.detector import YoloDetector
from backend.services.paths import StoragePaths


BACKEND_DIR = Path(__file__).resolve().parent


class DbSessionMiddleware(BaseHTTPMiddleware):
    def __init__(self, app: FastAPI, *, db_path: Path) -> None:
        super().__init__(app)
        self._db_path = db_path

    async def dispatch(self, request: Request, call_next) -> Response:
        con = db_service.connect(db_path=self._db_path)
        try:
            request.state.db = con
            return await call_next(request)
        finally:
            try:
                con.close()
            except Exception:
                pass


def create_app() -> FastAPI:
    app = FastAPI(title="VidGuard AI", version="1.0.0")

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    storage = StoragePaths(backend_dir=BACKEND_DIR)
    storage.videos_dir.mkdir(parents=True, exist_ok=True)
    storage.frames_dir.mkdir(parents=True, exist_ok=True)
    storage.clips_dir.mkdir(parents=True, exist_ok=True)

    db_path = BACKEND_DIR / "db.sqlite"
    con = db_service.connect(db_path=db_path)
    try:
        db_service.init_db(con)
    finally:
        con.close()

    detector = YoloDetector()

    app.add_middleware(DbSessionMiddleware, db_path=db_path)
    app.state.storage = storage
    app.state.detector = detector

    app.include_router(upload_router)
    app.include_router(query_router)
    app.include_router(live_router)

    app.mount("/static", StaticFiles(directory=str(storage.storage_dir)), name="static")

    return app


app = create_app()

