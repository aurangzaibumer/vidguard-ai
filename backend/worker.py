from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from backend.services import db as db_service
from backend.services.action_recognition import ActionRecognizer
from backend.services.detector import YoloDetector
from backend.services.paths import StoragePaths
from backend.services.video_processing import ProcessingConfig, process_video


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description="VidGuard background video processor")
    p.add_argument("--backend-dir", required=True, help="Path to backend directory")
    p.add_argument("--video-id", required=True)
    p.add_argument("--video-path", required=True)
    p.add_argument("--camera-id", default="", help="Logical camera id for pipeline events")
    args = p.parse_args(argv)

    backend_dir = Path(args.backend_dir).resolve()
    storage = StoragePaths(backend_dir=backend_dir)
    storage.videos_dir.mkdir(parents=True, exist_ok=True)
    storage.frames_dir.mkdir(parents=True, exist_ok=True)
    storage.clips_dir.mkdir(parents=True, exist_ok=True)

    con = db_service.connect(db_path=backend_dir / "db.sqlite")
    try:
        db_service.init_db(con)
        db_service.update_video_status(con, video_id=args.video_id, status="processing")

        row = db_service.get_video(con, args.video_id)
        camera_id = args.camera_id.strip() or (row.get("camera_id") if row else "") or "uploaded"

        detector = YoloDetector()
        recognizer = ActionRecognizer()

        proc_fps = float(os.environ.get("VIDGUARD_PROCESSING_FPS", "5"))
        persist_fps = float(os.environ.get("VIDGUARD_PERSIST_FPS", "1"))
        cfg = ProcessingConfig(processing_fps=proc_fps, persist_fps=persist_fps)

        def _progress(processed_frames: int, total_frames, last_ts_sec) -> None:
            db_service.update_video_progress(
                con,
                video_id=args.video_id,
                processed_frames=processed_frames,
                total_frames=total_frames,
                last_ts_sec=last_ts_sec,
            )
            if processed_frames % 10 == 0:
                con.commit()

        process_video(
            con=con,
            storage=storage,
            video_id=args.video_id,
            camera_id=camera_id,
            video_path=Path(args.video_path),
            detector=detector,
            action_recognizer=recognizer,
            config=cfg,
            progress_cb=_progress,
        )
        db_service.update_video_status(con, video_id=args.video_id, status="processed")
        con.commit()
        return 0
    except Exception as e:
        try:
            db_service.update_video_status(con, video_id=args.video_id, status="failed", error=str(e))
            con.commit()
        except Exception:
            pass
        return 1
    finally:
        con.close()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
