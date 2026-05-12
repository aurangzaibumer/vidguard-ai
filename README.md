## VidGuard AI (FYP)

Local video surveillance analytics demo with an upgraded pipeline:

- **YOLO11** detection (`VIDGUARD_YOLO_WEIGHTS`, default `yolo11n.pt`)
- **ByteTrack** via Ultralytics `track(..., tracker="bytetrack.yaml")`
- **16-frame clips** per track → **R3D-18** Kinetics-pretrained action recognition (`torchvision`)
- **Decision filter** → SQLite **`events`** + optional **`alerts`** with evidence JPEG / clip MP4
- **Search**: legacy label search (`person|car|bicycle`) plus natural-language-style filters on events
- **Optional RTSP live ingest** via `POST /live/start`
- **Standalone VLM CCTV preview** — [`vision_pipeline.py`](vision_pipeline.py): RTSP live window, YOLO person boxes, and periodic **Gemini 1.5 Flash** (or **Ollama** / offline) campus-activity checks (fights, crowds, climbing, vandalism, fire/smoke) with JSON overlay

Constraints are **CPU-first by default**; GPU acceleration is optional and recommended for higher FPS.

### Architecture

Video file → OpenCV decode → track+detect → per-person clip buffer (16 frames) → R3D-18 → decision → `events` + `storage/clips/...`

Parallel **persist** stream stores sampled JPEGs + JSON detections for the UI at `persist_fps`.

### Environment variables

| Variable | Purpose |
|---------|---------|
| `VIDGUARD_YOLO_WEIGHTS` | Ultralytics weights path (default `yolo11n.pt`) |
| `VIDGUARD_PROCESSING_FPS` | Tracker/action sampling rate (default `5`) |
| `VIDGUARD_PERSIST_FPS` | Stored frames rate for analytics/search (default `1`) |
| `VIDGUARD_TORCH_DEVICE` | `cpu` or `cuda` for R3D-18 |
| `VIDGUARD_R3D_CHECKPOINT` | Optional fine-tuned checkpoint for `r3d_18` |
| `VIDGUARD_LIVE_MAX_FRAMES` | Stop RTSP worker after N processed frames (CPU safety); default `50000` in code |
| `VIDGUARD_QUERY_EMBEDDING_JSON` | Optional JSON array for stub semantic search (`GET /search?mode=semantic`) |
| `CUDA_VISIBLE_DEVICES` | Restrict visible GPUs (e.g. `0` or empty for CPU-only CUDA visibility) |
| `GOOGLE_API_KEY` / `GEMINI_API_KEY` | Google AI Studio key for **Gemini** in [`vision_pipeline.py`](vision_pipeline.py) (optional if using Ollama or offline mode) |
| `VIDGUARD_RTSP_URL` / `RTSP_URL` | Default RTSP URL for `vision_pipeline.py` when `--rtsp-url` is omitted |
| `VIDGUARD_OLLAMA_MODEL` | Local vision model for `vision_pipeline.py` (e.g. `llava:latest`); no Google key required |
| `VIDGUARD_OLLAMA_HOST` | Ollama API base (default `http://127.0.0.1:11434`) |
| `VIDGUARD_VLM_INTERVAL_SEC` | Seconds between VLM frame analyses in `vision_pipeline.py` (default `2.0`) |
| `VIDGUARD_YOLO_INTERVAL_SEC` | Minimum seconds between YOLO `track()` calls in `vision_pipeline.py` (default `0.2`) |

Never commit secrets; pass RTSP credentials via env or secure storage on the deployment machine.

### Run (development)

#### 0) Prerequisites

- **Python 3.9+**
- Git

#### 1) Virtualenv

```bash
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\Activate.ps1
```

#### 2) Install dependencies

```bash
pip install -r backend/requirements.txt
```

Note: `torch` / `torchvision` are large downloads. `google-generativeai` is included for optional **Gemini** use in [`vision_pipeline.py`](vision_pipeline.py).

#### 3) API server

```bash
uvicorn backend.main:app --reload
```

Open `http://127.0.0.1:8000/docs`.

#### 4) Frontend (static)

```bash
cd frontend
python3 -m http.server 5173
```

Open `http://127.0.0.1:5173`.

#### 5) VLM live preview (optional)

From the **repository root** (so `backend` imports resolve), with a reachable RTSP URL:

```bash
export GOOGLE_API_KEY="..."   # from https://aistudio.google.com/apikey — for Gemini 1.5 Flash
python3 vision_pipeline.py --rtsp-url 'rtsp://user:pass@host:554/stream'
```

Or set `VIDGUARD_RTSP_URL` and run `python3 vision_pipeline.py`. **Without** a Google key you can use a local **Ollama** vision model (`export VIDGUARD_OLLAMA_MODEL=llava:latest` after `ollama pull llava`) or run in **offline** demo mode (YOLO boxes + fallback JSON on the HUD). Press **q** or **Esc** to quit.

Requires a **desktop display** (`cv2.imshow`). For API details and tuning, see the docstring at the top of [`vision_pipeline.py`](vision_pipeline.py).

### Main HTTP endpoints

- `POST /upload-video` — multipart `file` + optional `camera_id`
- `GET /status?video_id=...`
- `GET /results/{video_id}`
- `GET /events?video_id=...` — unified pipeline payload (`PipelineEvent`)
- `GET /alerts?video_id=...`
- `GET /analytics` and `GET /analytics/detail`
- `GET /search?query=...` — `person|car|bicycle` **or** natural phrases (`violent`, `crowd`, …)
- `GET /search?mode=semantic&query=ignored` — requires `VIDGUARD_QUERY_EMBEDDING_JSON`
- `POST /live/start` — JSON `{ "rtsp_url": "rtsp://...", "camera_id": "cam_01" }`

### Research helpers

See [`research/analyze_ucf_crime.py`](research/analyze_ucf_crime.py), [`research/compare_models.md`](research/compare_models.md), and [`research/augmentation_ablation.py`](research/augmentation_ablation.py).

### GPU notes

CPU mode reduces tracking/action FPS via env vars. On NVIDIA GPUs, install the appropriate `torch` wheel, set `VIDGUARD_TORCH_DEVICE=cuda`, optionally pin a GPU with `CUDA_VISIBLE_DEVICES=0`, and increase `VIDGUARD_PROCESSING_FPS`.

### Troubleshooting

- **Tracker / weights download**: first Ultralytics run downloads weights; requires network once.
- **RTSP latency**: use wired Ethernet, lower resolution at the camera, and tune `VIDGUARD_PROCESSING_FPS`.
- **`vision_pipeline.py` RTSP timeout / open failure**: confirm the URL in VLC or FFmpeg; check firewall paths to the camera; some networks block outbound RTSP from cloud sandboxes—run the script on the same LAN as the camera.
- **`vision_pipeline.py` Gemini errors**: verify quota and model availability; the script retries rate limits and falls back to a safe JSON assessment on persistent failure.
- **SQLite locked**: single writer; workers run out-of-process as today.
