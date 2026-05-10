# RTSP ingestion robustness

This document describes changes made to improve RTSP stream handling for the live CCTV pipeline (OpenCV + FFmpeg backend). Detection, tracking, and database logic were not modified.

## Problem

The live worker could start while `processed_frames` stayed at zero: `cv2.VideoCapture` sometimes reports opened RTSP handles but the first `read()` calls fail or return empty frames. The previous loop treated any failed read as fatal (`break`), exiting before any frames were persisted.

## Summary of changes

| Area | Change |
|------|--------|
| Capture backend | Use `cv2.CAP_FFMPEG` explicitly |
| Latency / backlog | Set `CAP_PROP_BUFFERSIZE` to `2` (best-effort; not always honored for RTSP) |
| Startup | Discard stale buffered frames with a short warm-up read loop |
| Diagnostics | Print whether the stream opened and whether each `read()` succeeded |
| Open failure | Raise `RuntimeError("Failed to open RTSP stream")` if `isOpened()` is false |
| Read failures | Skip invalid frames with `continue` instead of ending the worker |

## Files modified

### `backend/live_worker.py`

RTSP is opened only here before `process_rtsp_stream` runs.

- **Before:** `cv2.VideoCapture(rtsp_url)` and a check that raised with the URL in the message.
- **After:**
  - `cap = cv2.VideoCapture(args.rtsp_url, cv2.CAP_FFMPEG)`
  - `cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)`
  - Warm-up: `for _ in range(10): cap.read()`
  - `print("Stream opened:", cap.isOpened())`
  - `if not cap.isOpened(): raise RuntimeError("Failed to open RTSP stream")`

### `backend/services/video_processing.py`

Only the **`process_rtsp_stream`** read loop was changed. **`process_video`** (file-based uploads) is unchanged.

- **Before:** `ok, frame = cap.read()` → `break` on failure.
- **After:** `ret, frame = cap.read()` → `print("Frame read:", ret)` → `continue` if `not ret or frame is None`.

Everything after a successful read (YOLO, tracking, frames/clips, DB) is unchanged.

## Why `processed_frames` increases again

Progress reported to the API/DB comes from the persistence path inside `process_rtsp_stream` (`persist_frame_index` via `progress_cb`). Skipping bad reads keeps the loop alive until valid frames arrive; exiting immediately on the first bad read prevented any persisted frames.

## Operational note: debug prints and `/live/start`

When the API starts the worker (`POST /live/start`), [`backend/routes/live.py`](../backend/routes/live.py) may spawn the subprocess with stdout/stderr discarded (`DEVNULL`). In that case, **`print` output from the worker is not visible** in server logs.

To see `"Stream opened:"` and `"Frame read:"` messages, run the worker manually from a terminal, for example:

```bash
python -m backend.live_worker --backend-dir /path/to/backend --video-id <id> --rtsp-url rtsp://...
```

(Adjust paths and arguments to match your deployment.)

To capture logs for API-spawned workers, consider redirecting subprocess output to a log file or using the logging module instead of `print`—that would be a separate change outside this ingestion scope.

## Environment (unchanged)

CPU-only operation remains supported. Optional tuning:

- `VIDGUARD_LIVE_MAX_FRAMES` — cap processed frames for live sessions.
- `VIDGUARD_PROCESSING_FPS` / `VIDGUARD_PERSIST_FPS` — sampling rates for processing and DB persistence.
