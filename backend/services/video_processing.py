from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import cv2

from backend.services import db as db_service
from backend.services.detector import YoloV8Detector, detections_to_objects
from backend.services.paths import StoragePaths


@dataclass(frozen=True)
class ProcessingConfig:
    fps_sample: float = 1.0
    alert_person_threshold: int = 3  # alert when persons > threshold
    rapid_movement_enabled: bool = True
    rapid_movement_threshold_px: float = 60.0  # per-second centroid displacement threshold


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _center_xy(bbox_xyxy: list[float]) -> tuple[float, float]:
    x1, y1, x2, y2 = bbox_xyxy
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def _euclid(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def process_video(
    *,
    con,
    storage: StoragePaths,
    video_id: str,
    video_path: Path,
    detector: YoloV8Detector,
    config: ProcessingConfig = ProcessingConfig(),
    progress_cb=None,
) -> None:
    frames_out_dir = storage.frames_dir / video_id
    frames_out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError("Failed to open video for processing")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 0:
        fps = 25.0

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_sec = frame_count / fps if frame_count > 0 else None

    sample_every_sec = 1.0 / max(config.fps_sample, 1e-6)
    total_steps: Optional[int] = None
    if duration_sec is not None:
        total_steps = int(math.ceil(duration_sec / sample_every_sec)) + 1
    next_ts = 0.0
    frame_index = 0

    prev_person_centers: Optional[list[tuple[float, float]]] = None

    while True:
        if duration_sec is not None and next_ts > duration_sec:
            break

        cap.set(cv2.CAP_PROP_POS_MSEC, next_ts * 1000.0)
        ok, frame = cap.read()
        if not ok or frame is None:
            break

        dets = detector.detect(frame)
        objects = detections_to_objects(dets)

        frame_filename = f"{frame_index:06d}.jpg"
        frame_path = frames_out_dir / frame_filename
        cv2.imwrite(str(frame_path), frame)

        db_service.insert_frame(
            con,
            video_id=video_id,
            ts_sec=float(next_ts),
            frame_index=frame_index,
            frame_path=str(frame_path),
            objects=objects,
        )

        # Alerts: persons > threshold
        person_dets = [d for d in dets if d.label == "person"]
        if len(person_dets) > config.alert_person_threshold:
            db_service.insert_alert(
                con,
                video_id=video_id,
                ts_sec=float(next_ts),
                reason=f"crowd: persons={len(person_dets)}",
                frame_path=str(frame_path),
                created_at=_utc_now_iso(),
            )

        # Optional rapid movement heuristic (very simple)
        if config.rapid_movement_enabled and person_dets:
            centers = [_center_xy(d.bbox_xyxy) for d in person_dets]
            if prev_person_centers:
                # Compare average closest displacement (no tracking; just nearest-center matching)
                disps: list[float] = []
                for c in centers:
                    nearest = min((_euclid(c, p) for p in prev_person_centers), default=0.0)
                    disps.append(nearest)
                avg_disp = sum(disps) / max(len(disps), 1)
                if avg_disp >= config.rapid_movement_threshold_px:
                    db_service.insert_alert(
                        con,
                        video_id=video_id,
                        ts_sec=float(next_ts),
                        reason=f"rapid_movement: avg_disp_px={avg_disp:.1f}",
                        frame_path=str(frame_path),
                        created_at=_utc_now_iso(),
                    )
            prev_person_centers = centers
        elif config.rapid_movement_enabled:
            prev_person_centers = None

        frame_index += 1
        next_ts += sample_every_sec

        # commit periodically to keep DB consistent
        if frame_index % 10 == 0:
            if progress_cb:
                progress_cb(processed_frames=frame_index, total_frames=total_steps, last_ts_sec=float(next_ts))
            db_service.commit(con)

        if progress_cb and frame_index % 3 == 0:
            progress_cb(processed_frames=frame_index, total_frames=total_steps, last_ts_sec=float(next_ts))

    db_service.commit(con)
    if progress_cb:
        progress_cb(processed_frames=frame_index, total_frames=total_steps, last_ts_sec=float(next_ts))
    cap.release()

