from typing import Any, Optional

from pydantic import BaseModel


class UploadResponse(BaseModel):
    video_id: str
    status: str
    video_url: str


class DetectedObject(BaseModel):
    label: str
    confidence: float
    bbox_xyxy: list[float]  # [x1,y1,x2,y2]


class FrameResult(BaseModel):
    ts_sec: float
    objects: list[DetectedObject]
    frame_url: str


class SearchMatch(BaseModel):
    video_id: str
    ts_sec: float
    frame_url: str
    objects: list[dict[str, Any]]


class SearchResponse(BaseModel):
    query: str
    video_id: Optional[str] = None
    matches: list[SearchMatch]


class AlertItem(BaseModel):
    id: int
    video_id: str
    ts_sec: float
    reason: str
    frame_url: str
    created_at: str


class AnalyticsResponse(BaseModel):
    video_id: Optional[str] = None
    frames_with_person: int
    frames_with_car: int
    frames_with_bicycle: int
    total_vehicles_frames: int
    alert_count: int


class VideoStatusResponse(BaseModel):
    video_id: str
    status: str
    processed_frames: int
    total_frames: Optional[int] = None
    last_ts_sec: Optional[float] = None
    error: Optional[str] = None

