from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def crop_roi_bgr(frame: np.ndarray, bbox_xyxy: list[float], margin: float = 0.12) -> np.ndarray:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    mx = bw * margin
    my = bh * margin
    nx1 = int(max(0, x1 - mx))
    ny1 = int(max(0, y1 - my))
    nx2 = int(min(w - 1, x2 + mx))
    ny2 = int(min(h - 1, y2 + my))
    roi = frame[ny1 : ny2 + 1, nx1 : nx2 + 1]
    if roi.size == 0:
        return frame
    return roi


def write_mp4_clip(bgr_frames: list[np.ndarray], out_path: Path, fps: float = 8.0) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not bgr_frames:
        raise ValueError("no frames")
    h, w = bgr_frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"VideoWriter failed for {out_path}")
    try:
        for f in bgr_frames:
            if f.shape[0] != h or f.shape[1] != w:
                f = cv2.resize(f, (w, h))
            writer.write(f)
    finally:
        writer.release()
