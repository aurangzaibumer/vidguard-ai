from __future__ import annotations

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


class YoloV8Detector:
    def __init__(self, model_name: str = "yolov8n.pt") -> None:
        self.model = YOLO(model_name)

    def detect(self, bgr_frame: np.ndarray) -> list[Detection]:
        # Ultralytics accepts numpy arrays; output is per-image Result.
        results = self.model.predict(bgr_frame, verbose=False)
        if not results:
            return []

        r = results[0]
        names: dict[int, str] = r.names  # class id -> label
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


def detections_to_objects(dets: list[Detection]) -> list[dict[str, Any]]:
    return [
        {"label": d.label, "confidence": d.confidence, "bbox_xyxy": d.bbox_xyxy} for d in dets
    ]

