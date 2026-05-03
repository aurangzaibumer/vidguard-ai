from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import numpy as np
from ultralytics import YOLO


ALLOWED_LABELS = {"person", "car", "bicycle"}


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    bbox_xyxy: list[float]  # [x1,y1,x2,y2]


@dataclass(frozen=True)
class TrackedDetection:
    label: str
    confidence: float
    bbox_xyxy: list[float]
    track_id: int


class YoloDetector:
    """YOLO detect + ByteTrack via Ultralytics ``track()``."""

    def __init__(self, model_name: str | None = None) -> None:
        weights = model_name or os.environ.get("VIDGUARD_YOLO_WEIGHTS", "yolo11n.pt")
        self.model_name = weights
        self.model = YOLO(weights)

    def detect(self, bgr_frame: np.ndarray) -> list[Detection]:
        results = self.model.predict(bgr_frame, verbose=False)
        if not results:
            return []
        return _boxes_to_detections(results[0])

    def track(self, bgr_frame: np.ndarray) -> list[TrackedDetection]:
        results = self.model.track(
            bgr_frame,
            verbose=False,
            persist=True,
            tracker="bytetrack.yaml",
        )
        if not results:
            return []
        return _boxes_to_tracked(results[0])


def _boxes_to_detections(r: Any) -> list[Detection]:
    names: dict[int, str] = r.names
    detections: list[Detection] = []
    boxes = getattr(r, "boxes", None)
    if boxes is None:
        return []
    xyxy = boxes.xyxy
    conf = boxes.conf
    cls = boxes.cls
    if xyxy is None or conf is None or cls is None:
        return []
    xyxy_list = xyxy.cpu().numpy().tolist()
    conf_list = conf.cpu().numpy().tolist()
    cls_list = cls.cpu().numpy().tolist()
    for b, c, k in zip(xyxy_list, conf_list, cls_list):
        label = names.get(int(k), str(int(k)))
        if label not in ALLOWED_LABELS:
            continue
        detections.append(
            Detection(
                label=label,
                confidence=float(c),
                bbox_xyxy=[float(b[0]), float(b[1]), float(b[2]), float(b[3])],
            )
        )
    return detections


def _boxes_to_tracked(r: Any) -> list[TrackedDetection]:
    names: dict[int, str] = r.names
    out: list[TrackedDetection] = []
    boxes = getattr(r, "boxes", None)
    if boxes is None:
        return []
    xyxy = boxes.xyxy
    conf = boxes.conf
    cls = boxes.cls
    ids = getattr(boxes, "id", None)
    if xyxy is None or conf is None or cls is None:
        return []
    if ids is None:
        return []
    xyxy_list = xyxy.cpu().numpy().tolist()
    conf_list = conf.cpu().numpy().tolist()
    cls_list = cls.cpu().numpy().tolist()
    id_list = ids.cpu().numpy().tolist()
    for b, c, k, tid in zip(xyxy_list, conf_list, cls_list, id_list):
        label = names.get(int(k), str(int(k)))
        if label not in ALLOWED_LABELS:
            continue
        out.append(
            TrackedDetection(
                label=label,
                confidence=float(c),
                bbox_xyxy=[float(b[0]), float(b[1]), float(b[2]), float(b[3])],
                track_id=int(tid),
            )
        )
    return out


def detections_to_objects(dets: list[Detection]) -> list[dict[str, Any]]:
    return [
        {"label": d.label, "confidence": d.confidence, "bbox_xyxy": d.bbox_xyxy} for d in dets
    ]


# Backward compatibility
YoloV8Detector = YoloDetector
