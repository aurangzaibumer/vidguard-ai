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

### Run (Backend)

```bash
cd vidguard-ai-fyp
python -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
uvicorn backend.main:app --reload
```

Backend will be at `http://127.0.0.1:8000`.

### Run (Frontend)

Open `frontend/index.html` in your browser.

If your browser blocks `fetch()` due to file:// origin, run a tiny static server:

```bash
cd vidguard-ai-fyp/frontend
python -m http.server 5173
```

Then open `http://127.0.0.1:5173` and ensure backend is running.

