## VidGuard AI (FYP)

Local CPU-only video surveillance demo:

- Upload MP4 video
- Extract frames (1 frame/sec)
- Run YOLOv8n object detection (person, car, bicycle)
- Store results + alerts in SQLite
- Search + alerts + analytics UI (simple HTML + JS)

### Constraints

- No real-time CCTV streaming
- No GPU / heavy training
- Runs locally on CPU using lightweight pre-trained model only

## Run on any machine (beginner steps)

### 0) Prerequisites

- **Python 3.9+**
  - Confirm with: `python3 --version`
- **Git**
  - Confirm with: `git --version`

Notes:
- This repo **does not** include `.venv/` (virtualenv), uploaded videos, or the SQLite DB. Those are created locally.
- First install can be slow because packages like **PyTorch** and **OpenCV** are large.

### 1) Clone the repo

```bash
git clone <YOUR_REPO_URL>
cd vidguard-ai-fyp
```

### 2) Create and activate a virtual environment

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows (PowerShell):

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3) Install backend dependencies

```bash
pip install -r backend/requirements.txt
```

### 4) Start the backend (API)

```bash
uvicorn backend.main:app --reload
```

Backend will be at `http://127.0.0.1:8000`.

API docs: `http://127.0.0.1:8000/docs`

### 5) Start the frontend (UI)

The frontend is plain HTML/JS. Run a tiny static server:

```bash
cd frontend
python3 -m http.server 5173
```

Then open `http://127.0.0.1:5173` and ensure the backend is running.

### 6) Use the app

- Click **Upload & Process**
- You’ll see:
  - **Upload progress**
  - then **Processing progress** (frames processed)
- When done, use:
  - **Analytics**
  - **Alerts**
  - **Results (frames)**
  - **Search**

## Troubleshooting

- **Port already in use**
  - Backend: change port, e.g. `uvicorn backend.main:app --reload --port 8001`
  - Frontend: change port, e.g. `python3 -m http.server 5174`
- **Upload works but processing fails**
  - Check the UI status text (it will show `failed` + error if available).
  - Some systems may have issues with native packages (Torch/OpenCV). Recreate `.venv` and reinstall dependencies.

