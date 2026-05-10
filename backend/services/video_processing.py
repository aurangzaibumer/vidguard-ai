from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import cv2

from backend.services.action_recognition import CLIP_FRAMES, ActionRecognizer
from backend.services.clips import crop_roi_bgr, write_mp4_clip
from backend.services.decision import decide_action_severity
from backend.services import db as db_service
from backend.services.detector import YoloDetector, detections_to_objects
from backend.services.paths import StoragePaths
from backend.services.tracking import track_frame


@dataclass(frozen=True)
class ProcessingConfig:
    """processing_fps drives ByteTrack + action clips; persist_fps stores JPEG + legacy analytics."""

    processing_fps: float = 5.0
    persist_fps: float = 1.0
    alert_person_threshold: int = 3
    rapid_movement_enabled: bool = True
    rapid_movement_threshold_px: float = 60.0
    event_cooldown_sec: float = 4.0
    clip_fps: float = 8.0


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
    camera_id: str,
    video_path: Path,
    detector: YoloDetector,
    action_recognizer: Optional[ActionRecognizer] = None,
    config: ProcessingConfig = ProcessingConfig(),
    progress_cb: Optional[Callable[..., None]] = None,
) -> None:
    frames_out_dir = storage.frames_dir / video_id
    frames_out_dir.mkdir(parents=True, exist_ok=True)
    clips_out_dir = storage.clips_dir / video_id
    clips_out_dir.mkdir(parents=True, exist_ok=True)

    recognizer = action_recognizer or ActionRecognizer()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError("Failed to open video for processing")

    fps_native = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps_native <= 0:
        fps_native = 25.0

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_sec = frame_count / fps_native if frame_count > 0 else None

    proc_dt = 1.0 / max(config.processing_fps, 1e-6)
    persist_every = max(1, int(round(max(config.processing_fps, 1e-6) / max(config.persist_fps, 1e-6))))

    total_steps: Optional[int] = None
    if duration_sec is not None:
        total_steps = int(math.ceil(duration_sec / proc_dt)) + 2

    next_ts = 0.0
    proc_idx = 0
    persist_frame_index = 0

    prev_person_centers: Optional[list[tuple[float, float]]] = None

    # track_id -> deque of (crop_bgr, ts_sec, full_frame_for_clip)
    buffers: dict[int, deque] = defaultdict(lambda: deque(maxlen=CLIP_FRAMES))
    clip_full_frames: dict[int, deque] = defaultdict(lambda: deque(maxlen=CLIP_FRAMES))
    last_emit_ts: dict[int, float] = {}

    event_seq = 0

    while True:
        if duration_sec is not None and next_ts > duration_sec:
            break

        cap.set(cv2.CAP_PROP_POS_MSEC, next_ts * 1000.0)
        ok, frame = cap.read()
        if not ok or frame is None:
            break

        tracked = track_frame(detector, frame)

        # --- Action pipeline on tracked persons ---
        persons = [t for t in tracked if t.label == "person"]
        for p in persons:
            tid = p.track_id
            roi = crop_roi_bgr(frame, p.bbox_xyxy)
            buffers[tid].append((roi, float(next_ts)))
            clip_full_frames[tid].append(frame.copy())

        for tid in list(buffers.keys()):
            if len(buffers[tid]) != CLIP_FRAMES:
                continue

            crops_ts = list(buffers[tid])
            crops = [x[0] for x in crops_ts]
            ts_mid = crops_ts[len(crops_ts) // 2][1]

            last_ts = last_emit_ts.get(tid, -1e9)
            if float(next_ts) - last_ts < config.event_cooldown_sec:
                buffers[tid].popleft()
                clip_full_frames[tid].popleft()
                continue

            pred = recognizer.predict(crops)
            decision = decide_action_severity(
                raw_label=str(pred.get("action", "unknown")),
                confidence=float(pred.get("confidence", 0.0)),
            )
            clip_name = f"clip_{video_id}_{tid}_{event_seq:04d}.mp4"
            clip_path = clips_out_dir / clip_name
            try:
                write_mp4_clip(list(clip_full_frames[tid]), clip_path, fps=config.clip_fps)
            except Exception:
                clip_path = None

            created = _utc_now_iso()
            clip_abs = str(clip_path) if clip_path and clip_path.exists() else None
            desc = f"{decision.action} ({decision.alert_level}) track={tid}"
            event_db_id = db_service.insert_event(
                con,
                video_id=video_id,
                camera_id=camera_id,
                track_id=tid,
                timestamp_sec=float(ts_mid),
                object_class="person",
                action=decision.action,
                confidence=float(pred.get("confidence", 0.0)),
                severity=decision.alert_level,
                clip_path=clip_abs,
                created_at=created,
                description_text=desc,
                embedding_json=None,
            )

            if decision.alert_level in ("medium", "high"):
                mid_fr = list(clip_full_frames[tid])[CLIP_FRAMES // 2]
                ev_path = frames_out_dir / f"ev_{event_db_id}.jpg"
                cv2.imwrite(str(ev_path), mid_fr)
                db_service.insert_alert(
                    con,
                    video_id=video_id,
                    ts_sec=float(ts_mid),
                    reason=f"event:{decision.action}:{decision.alert_level}",
                    frame_path=str(ev_path),
                    created_at=created,
                )

            last_emit_ts[tid] = float(next_ts)
            event_seq += 1
            buffers[tid].clear()
            clip_full_frames[tid].clear()

        # --- Persist frames + detections at persist_fps ---
        if proc_idx % persist_every == 0:
            dets = detector.detect(frame)
            objects = detections_to_objects(dets)

            frame_filename = f"{persist_frame_index:06d}.jpg"
            frame_path = frames_out_dir / frame_filename
            cv2.imwrite(str(frame_path), frame)

            fid = db_service.insert_frame(
                con,
                video_id=video_id,
                ts_sec=float(next_ts),
                frame_index=persist_frame_index,
                frame_path=str(frame_path),
                objects=objects,
            )

            # Prefer tracked boxes for track_id when timestamps align
            track_map = {(round(t.bbox_xyxy[0]), round(t.bbox_xyxy[1])): t.track_id for t in tracked}
            for d in dets:
                tid: Optional[int] = None
                key = (round(d.bbox_xyxy[0]), round(d.bbox_xyxy[1]))
                tid = track_map.get(key)
                db_service.insert_detection(
                    con,
                    frame_id=fid,
                    label=d.label,
                    confidence=d.confidence,
                    bbox=d.bbox_xyxy,
                    track_id=tid,
                )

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

            if config.rapid_movement_enabled and person_dets:
                centers = [_center_xy(d.bbox_xyxy) for d in person_dets]
                if prev_person_centers:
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

            persist_frame_index += 1

        proc_idx += 1
        next_ts += proc_dt

        if proc_idx % 10 == 0:
            if progress_cb:
                progress_cb(processed_frames=persist_frame_index, total_frames=total_steps, last_ts_sec=float(next_ts))
            db_service.commit(con)
        if progress_cb and proc_idx % 3 == 0:
            progress_cb(processed_frames=persist_frame_index, total_frames=total_steps, last_ts_sec=float(next_ts))

    db_service.commit(con)
    if progress_cb:
        progress_cb(processed_frames=persist_frame_index, total_frames=total_steps, last_ts_sec=float(next_ts))
    cap.release()


def process_rtsp_stream(
    *,
    con,
    storage: StoragePaths,
    video_id: str,
    camera_id: str,
    cap: cv2.VideoCapture,
    detector: YoloDetector,
    action_recognizer: Optional[ActionRecognizer] = None,
    config: ProcessingConfig = ProcessingConfig(),
    progress_cb: Optional[Callable[..., None]] = None,
    max_proc_frames: Optional[int] = None,
) -> None:
    """Same pipeline as ``process_video`` but sequential grabs (no timestamp seeking), for RTSP/live."""
    frames_out_dir = storage.frames_dir / video_id
    frames_out_dir.mkdir(parents=True, exist_ok=True)
    clips_out_dir = storage.clips_dir / video_id
    clips_out_dir.mkdir(parents=True, exist_ok=True)

    recognizer = action_recognizer or ActionRecognizer()

    proc_dt = 1.0 / max(config.processing_fps, 1e-6)
    persist_every = max(1, int(round(max(config.processing_fps, 1e-6) / max(config.persist_fps, 1e-6))))

    proc_idx = 0
    persist_frame_index = 0
    next_ts = 0.0

    prev_person_centers: Optional[list[tuple[float, float]]] = None

    buffers: dict[int, deque] = defaultdict(lambda: deque(maxlen=CLIP_FRAMES))
    clip_full_frames: dict[int, deque] = defaultdict(lambda: deque(maxlen=CLIP_FRAMES))
    last_emit_ts: dict[int, float] = {}

    event_seq = 0

    while True:
        if max_proc_frames is not None and proc_idx >= max_proc_frames:
            break

        ret, frame = cap.read()
        print("Frame read:", ret)
        if not ret or frame is None:
            continue

        tracked = track_frame(detector, frame)

        persons = [t for t in tracked if t.label == "person"]
        for p in persons:
            tid = p.track_id
            roi = crop_roi_bgr(frame, p.bbox_xyxy)
            buffers[tid].append((roi, float(next_ts)))
            clip_full_frames[tid].append(frame.copy())

        for tid in list(buffers.keys()):
            if len(buffers[tid]) != CLIP_FRAMES:
                continue

            crops_ts = list(buffers[tid])
            crops = [x[0] for x in crops_ts]
            ts_mid = crops_ts[len(crops_ts) // 2][1]

            last_ts = last_emit_ts.get(tid, -1e9)
            if float(next_ts) - last_ts < config.event_cooldown_sec:
                buffers[tid].popleft()
                clip_full_frames[tid].popleft()
                continue

            pred = recognizer.predict(crops)
            decision = decide_action_severity(
                raw_label=str(pred.get("action", "unknown")),
                confidence=float(pred.get("confidence", 0.0)),
            )
            clip_name = f"clip_{video_id}_{tid}_{event_seq:04d}.mp4"
            clip_path = clips_out_dir / clip_name
            try:
                write_mp4_clip(list(clip_full_frames[tid]), clip_path, fps=config.clip_fps)
            except Exception:
                clip_path = None

            created = _utc_now_iso()
            clip_abs = str(clip_path) if clip_path and clip_path.exists() else None
            desc = f"{decision.action} ({decision.alert_level}) track={tid}"
            event_db_id = db_service.insert_event(
                con,
                video_id=video_id,
                camera_id=camera_id,
                track_id=tid,
                timestamp_sec=float(ts_mid),
                object_class="person",
                action=decision.action,
                confidence=float(pred.get("confidence", 0.0)),
                severity=decision.alert_level,
                clip_path=clip_abs,
                created_at=created,
                description_text=desc,
                embedding_json=None,
            )

            if decision.alert_level in ("medium", "high"):
                mid_fr = list(clip_full_frames[tid])[CLIP_FRAMES // 2]
                ev_path = frames_out_dir / f"ev_{event_db_id}.jpg"
                cv2.imwrite(str(ev_path), mid_fr)
                db_service.insert_alert(
                    con,
                    video_id=video_id,
                    ts_sec=float(ts_mid),
                    reason=f"live_event:{decision.action}:{decision.alert_level}",
                    frame_path=str(ev_path),
                    created_at=created,
                )

            last_emit_ts[tid] = float(next_ts)
            event_seq += 1
            buffers[tid].clear()
            clip_full_frames[tid].clear()

        if proc_idx % persist_every == 0:
            dets = detector.detect(frame)
            objects = detections_to_objects(dets)

            frame_filename = f"{persist_frame_index:06d}.jpg"
            frame_path = frames_out_dir / frame_filename
            cv2.imwrite(str(frame_path), frame)

            fid = db_service.insert_frame(
                con,
                video_id=video_id,
                ts_sec=float(next_ts),
                frame_index=persist_frame_index,
                frame_path=str(frame_path),
                objects=objects,
            )

            track_map = {(round(t.bbox_xyxy[0]), round(t.bbox_xyxy[1])): t.track_id for t in tracked}
            for d in dets:
                key = (round(d.bbox_xyxy[0]), round(d.bbox_xyxy[1]))
                tid = track_map.get(key)
                db_service.insert_detection(
                    con,
                    frame_id=fid,
                    label=d.label,
                    confidence=d.confidence,
                    bbox=d.bbox_xyxy,
                    track_id=tid,
                )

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

            if config.rapid_movement_enabled and person_dets:
                centers = [_center_xy(d.bbox_xyxy) for d in person_dets]
                if prev_person_centers:
                    disps = []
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

            persist_frame_index += 1

        proc_idx += 1
        next_ts += proc_dt

        if proc_idx % 10 == 0:
            if progress_cb:
                progress_cb(processed_frames=persist_frame_index, total_frames=max_proc_frames, last_ts_sec=float(next_ts))
            db_service.commit(con)
        if progress_cb and proc_idx % 3 == 0:
            progress_cb(processed_frames=persist_frame_index, total_frames=max_proc_frames, last_ts_sec=float(next_ts))

    db_service.commit(con)
    if progress_cb:
        progress_cb(processed_frames=persist_frame_index, total_frames=max_proc_frames, last_ts_sec=float(next_ts))
