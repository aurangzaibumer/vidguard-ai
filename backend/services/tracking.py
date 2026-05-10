"""
ByteTrack integration via Ultralytics (``YOLO.track(..., tracker='bytetrack.yaml')``).

Keeps tracking logic in one place so the video pipeline can swap implementations later.
"""

from __future__ import annotations

import numpy as np

from backend.services.detector import TrackedDetection, YoloDetector


def track_frame(detector: YoloDetector, bgr_frame: np.ndarray) -> list[TrackedDetection]:
    return detector.track(bgr_frame)
