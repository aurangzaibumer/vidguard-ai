from typing import Any, Optional

from pydantic import BaseModel, Field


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
    objects: list[dict[str, Any]] = Field(default_factory=list)
    match_type: str = "frame"
    action: Optional[str] = None
    severity: Optional[str] = None
    evidence_clip: Optional[str] = None


class SearchResponse(BaseModel):
    query: str
    video_id: Optional[str] = None
    mode: str = "keyword"
    matches: list[SearchMatch]


class AlertItem(BaseModel):
    id: int
    video_id: str
    ts_sec: float
    reason: str
    frame_url: str
    created_at: str


class PipelineEvent(BaseModel):
    """Unified pipeline output for detect → track → action → decision."""

    timestamp: float
    camera_id: str
    track_id: int
    object: str
    action: str
    confidence: float
    alert_level: str
    evidence_clip: Optional[str] = None
    video_id: str
    event_id: int


class AnalyticsResponse(BaseModel):
    video_id: Optional[str] = None
    frames_with_person: int
    frames_with_car: int
    frames_with_bicycle: int
    total_vehicles_frames: int
    alert_count: int
    event_count: int = 0
    violence_event_count: int = 0


class TimelineBucket(BaseModel):
    bucket_start_sec: float
    count: int


class AnalyticsDetailResponse(BaseModel):
    video_id: Optional[str] = None
    summary: AnalyticsResponse
    timeline: list[TimelineBucket]
    object_frequency: dict[str, int]


class VideoStatusResponse(BaseModel):
    video_id: str
    status: str
    processed_frames: int
    total_frames: Optional[int] = None
    last_ts_sec: Optional[float] = None
    error: Optional[str] = None


class LiveStartRequest(BaseModel):
    rtsp_url: str
    camera_id: str = "live_cam"


class LiveStartResponse(BaseModel):
    session_id: str
    status: str
    message: str


class SemanticSearchStubResponse(BaseModel):
    enabled: bool
    detail: str
