#!/usr/bin/env python3
"""
VidGuard AI — VLM-assisted CCTV preview (RTSP + hybrid YOLO person boxes).

Run from the **project root** (so ``backend`` is importable):

    python vision_pipeline.py --rtsp-url 'rtsp://user:pass@host:554/stream'

Or set a default URL and omit the flag::

    export VIDGUARD_RTSP_URL='rtsp://...'
    python vision_pipeline.py

**Vision backends (pick one; no cloud API key required for local Ollama):**

1. **Gemini 1.5 Flash** (cloud): set ``GOOGLE_API_KEY`` or ``GEMINI_API_KEY``
   from `Google AI Studio <https://aistudio.google.com/apikey>`_.
2. **Ollama** (local, no Google key): install Ollama, pull a vision model, then e.g.::

    export VIDGUARD_OLLAMA_MODEL=llava:latest

   Optional: ``VIDGUARD_OLLAMA_HOST`` (default ``http://127.0.0.1:11434``).

3. **Offline demo**: if neither API key nor Ollama model is set, the HUD shows a
   structured fallback JSON and YOLO boxes still run.

**RTSP tips:** use wired Ethernet where possible; lower camera resolution if the
stream stutters. Tune ``VIDGUARD_YOLO_INTERVAL_SEC`` (default ``0.2``) to balance
CPU vs box smoothness.

**Other env:** ``VIDGUARD_YOLO_WEIGHTS`` (default ``yolo11n.pt``) — same as the rest
of VidGuard.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np

# Project imports: run as ``python vision_pipeline.py`` from repo root.
from backend.services.detector import YoloDetector, TrackedDetection

GEMINI_MODEL = "gemini-1.5-flash"

VLM_PROMPT = (
    'Analyze this CCTV frame from a university campus. Do you see any of the '
    "following: fights, massive crowd gathering, wall climbing, vandalism, or fire? "
    "Return your answer in strict JSON format with keys: "
    "'suspicious_activity_detected' (boolean), 'activity_type' (string or null), "
    "'confidence' (high/medium/low), and 'description' (brief summary). "
    "Return only JSON, no markdown or extra text."
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parent


def _ensure_sys_path() -> None:
    root = _repo_root()
    sroot = str(root)
    if sroot not in sys.path:
        sys.path.insert(0, sroot)


def _jpeg_bytes(bgr: np.ndarray, quality: int = 85) -> bytes:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok or buf is None:
        raise RuntimeError("cv2.imencode failed for JPEG")
    return bytes(buf)


def _strip_json_fences(text: str) -> str:
    t = text.strip()
    m = re.match(r"^```(?:json)?\s*([\s\S]*?)\s*```$", t, re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return t


def _parse_vlm_json(text: str) -> dict[str, Any]:
    raw = _strip_json_fences(text)
    return json.loads(raw)


def _normalize_assessment(data: Any) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError("VLM JSON root must be an object")
    susp = bool(data.get("suspicious_activity_detected"))
    act = data.get("activity_type")
    if act is not None and not isinstance(act, str):
        act = str(act)
    conf = data.get("confidence")
    if isinstance(conf, str):
        conf = conf.strip().lower()
    if conf not in ("high", "medium", "low"):
        conf = "low"
    desc = data.get("description")
    if not isinstance(desc, str):
        desc = str(desc) if desc is not None else ""
    return {
        "suspicious_activity_detected": susp,
        "activity_type": act,
        "confidence": conf,
        "description": desc,
    }


def _fallback_assessment(description: str) -> dict[str, Any]:
    return {
        "suspicious_activity_detected": False,
        "activity_type": None,
        "confidence": "low",
        "description": description,
    }


def _get_google_api_key() -> Optional[str]:
    return os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")


def _call_gemini(jpeg_bytes: bytes, *, max_retries: int = 4) -> str:
    import google.generativeai as genai
    from google.api_core import exceptions as gexc

    key = _get_google_api_key()
    if not key:
        raise RuntimeError("Gemini selected but GOOGLE_API_KEY/GEMINI_API_KEY is unset")

    genai.configure(api_key=key)
    model = genai.GenerativeModel(GEMINI_MODEL)

    image_part = {"mime_type": "image/jpeg", "data": jpeg_bytes}
    delay = 1.0
    cap_delay = 30.0
    last_err: Optional[BaseException] = None

    for attempt in range(max_retries):
        try:
            response = model.generate_content([VLM_PROMPT, image_part])
            text = getattr(response, "text", None) or ""
            if not text.strip():
                cand = getattr(response, "candidates", None) or []
                if cand and getattr(cand[0], "finish_reason", None):
                    raise RuntimeError(f"empty response, finish_reason={cand[0].finish_reason}")
                raise RuntimeError("empty response from Gemini")
            return text
        except (gexc.ResourceExhausted, gexc.ServiceUnavailable, gexc.DeadlineExceeded) as e:
            last_err = e
        except Exception as e:
            # Retry on generic transport-ish failures if message hints rate limit
            msg = str(e).lower()
            if "429" in msg or "resource exhausted" in msg or "unavailable" in msg:
                last_err = e
            else:
                raise
        if attempt < max_retries - 1:
            jitter = random.uniform(0.0, 0.25 * delay)
            time.sleep(min(delay + jitter, cap_delay))
            delay = min(delay * 2.0, cap_delay)
    if last_err:
        raise last_err
    raise RuntimeError("Gemini call failed after retries")


def _call_ollama(jpeg_bytes: bytes, host: str, model: str) -> str:
    url = host.rstrip("/") + "/api/chat"
    b64 = base64.standard_b64encode(jpeg_bytes).decode("ascii")
    body = json.dumps(
        {
            "model": model,
            "stream": False,
            "messages": [
                {
                    "role": "user",
                    "content": VLM_PROMPT,
                    "images": [b64],
                }
            ],
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"Ollama HTTP {e.code}: {e.read().decode('utf-8', errors='replace')}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"Ollama connection failed: {e}") from e

    msg = (payload.get("message") or {}) if isinstance(payload, dict) else {}
    content = msg.get("content")
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError(f"unexpected Ollama response: {payload!r}")
    return content


def _choose_vlm_caller() -> tuple[str, Callable[[bytes], str]]:
    if _get_google_api_key():
        return "gemini", _call_gemini
    ollama_model = os.environ.get("VIDGUARD_OLLAMA_MODEL", "").strip()
    if ollama_model:
        host = os.environ.get("VIDGUARD_OLLAMA_HOST", "http://127.0.0.1:11434").strip()

        def _ollama_wrapper(jpeg: bytes) -> str:
            return _call_ollama(jpeg, host, ollama_model)

        return f"ollama:{ollama_model}", _ollama_wrapper
    return "offline", lambda _: "{}"


def _vlm_worker(
    *,
    stop: threading.Event,
    frame_lock: threading.Lock,
    latest_frame: list[Optional[np.ndarray]],
    result_lock: threading.Lock,
    assessment_store: list[dict[str, Any]],
    status_store: list[str],
    interval_sec: float,
    call_vlm: Callable[[bytes], str],
    backend_name: str,
) -> None:
    next_t = time.monotonic()
    while not stop.is_set():
        now = time.monotonic()
        sleep_for = next_t - now
        if sleep_for > 0:
            if stop.wait(timeout=sleep_for):
                break
        next_t = time.monotonic() + interval_sec

        snap: Optional[np.ndarray] = None
        with frame_lock:
            if latest_frame[0] is not None:
                snap = latest_frame[0].copy()

        if snap is None:
            continue

        if backend_name == "offline":
            with result_lock:
                assessment_store[0] = _fallback_assessment(
                    "VLM disabled: set GOOGLE_API_KEY/GEMINI_API_KEY for Gemini, "
                    "or VIDGUARD_OLLAMA_MODEL for local Ollama."
                )
                status_store[0] = "offline"
            continue

        jpeg = _jpeg_bytes(snap)
        try:
            text = call_vlm(jpeg)
            try:
                data = _parse_vlm_json(text)
                normalized = _normalize_assessment(data)
            except (json.JSONDecodeError, TypeError, KeyError, ValueError) as e:
                raise RuntimeError(f"invalid VLM JSON: {e}; raw={text[:400]!r}") from e
            with result_lock:
                assessment_store[0] = normalized
                status_store[0] = f"{backend_name}: ok"
        except Exception as e:
            desc = f"VLM unavailable ({type(e).__name__}: {e})"
            with result_lock:
                assessment_store[0] = _fallback_assessment(desc)
                status_store[0] = f"{backend_name}: error"


def _draw_transparent_panel(
    frame: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    alpha: float = 0.55,
) -> None:
    x2 = min(frame.shape[1], x + w)
    y2 = min(frame.shape[0], y + h)
    x = max(0, x)
    y = max(0, y)
    roi = frame[y:y2, x:x2]
    if roi.size == 0:
        return
    overlay = roi.copy()
    overlay[:] = (30, 30, 30)
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0, dst=roi)


def _draw_wrapped_text(
    frame: np.ndarray,
    text: str,
    origin_x: int,
    origin_y: int,
    max_width_px: int,
    line_height: int,
    color: tuple[int, int, int],
    font_scale: float,
    max_lines: int,
) -> int:
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1
    words = text.replace("\r", "").split()
    lines: list[str] = []
    cur = ""
    for w in words:
        test = (cur + " " + w).strip()
        (tw, _), _ = cv2.getTextSize(test, font, font_scale, thickness)
        if tw <= max_width_px or not cur:
            cur = test
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    lines = lines[:max_lines]
    y = origin_y
    for ln in lines:
        cv2.putText(frame, ln, (origin_x, y), font, font_scale, color, thickness, cv2.LINE_AA)
        y += line_height
    return y


def _draw_hud(
    frame: np.ndarray,
    assessment: dict[str, Any],
    backend_status: str,
    fps: float,
) -> None:
    h, w = frame.shape[:2]
    panel_w = min(int(w * 0.48), 520)
    panel_h = min(int(h * 0.36), 220)
    margin = 12
    _draw_transparent_panel(frame, margin, margin, panel_w, panel_h, alpha=0.5)

    suspicious = bool(assessment.get("suspicious_activity_detected"))
    if suspicious:
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 6)

    json_text = json.dumps(assessment, indent=2, ensure_ascii=False)
    status_line = f"{backend_status} | preview ~{fps:.1f} FPS"
    y = margin + 18
    y = _draw_wrapped_text(
        frame,
        json_text,
        margin + 8,
        y,
        max_width_px=panel_w - 16,
        line_height=16,
        color=(220, 255, 220),
        font_scale=0.45,
        max_lines=10,
    )
    _draw_wrapped_text(
        frame,
        status_line,
        margin + 8,
        min(y + 8, margin + panel_h - 8),
        max_width_px=panel_w - 16,
        line_height=14,
        color=(180, 200, 255),
        font_scale=0.42,
        max_lines=2,
    )


def _draw_tracks(frame: np.ndarray, tracks: list[TrackedDetection]) -> None:
    for t in tracks:
        if t.label != "person":
            continue
        x1, y1, x2, y2 = [int(round(v)) for v in t.bbox_xyxy]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 128), 2)
        label = f"id {t.track_id} {t.confidence:.2f}"
        cv2.putText(
            frame,
            label,
            (x1, max(y1 - 6, 16)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 200),
            1,
            cv2.LINE_AA,
        )


def main(argv: Optional[list[str]] = None) -> int:
    _ensure_sys_path()

    p = argparse.ArgumentParser(description="VidGuard VLM CCTV preview (RTSP + YOLO boxes)")
    p.add_argument(
        "--rtsp-url",
        default=os.environ.get("VIDGUARD_RTSP_URL") or os.environ.get("RTSP_URL") or "",
        help="RTSP URL (or set VIDGUARD_RTSP_URL / RTSP_URL)",
    )
    p.add_argument("--window-name", default="VidGuard VLM — NED Campus CCTV")
    p.add_argument(
        "--yolo-interval-sec",
        type=float,
        default=float(os.environ.get("VIDGUARD_YOLO_INTERVAL_SEC", "0.2")),
        help="Minimum seconds between YOLO track runs (lower = smoother boxes, more CPU)",
    )
    p.add_argument(
        "--vlm-interval-sec",
        type=float,
        default=float(os.environ.get("VIDGUARD_VLM_INTERVAL_SEC", "2.0")),
        help="Seconds between VLM frame analyses",
    )
    args = p.parse_args(argv)

    rtsp = (args.rtsp_url or "").strip()
    if not rtsp:
        print("ERROR: pass --rtsp-url or set VIDGUARD_RTSP_URL", file=sys.stderr)
        return 2

    cap = cv2.VideoCapture(rtsp, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
    for _ in range(8):
        cap.read()
    if not cap.isOpened():
        print("ERROR: failed to open RTSP stream", file=sys.stderr)
        return 1

    detector = YoloDetector()
    backend_name, call_vlm = _choose_vlm_caller()

    stop = threading.Event()
    frame_lock = threading.Lock()
    latest_frame: list[Optional[np.ndarray]] = [None]

    result_lock = threading.Lock()
    assessment_store: list[dict[str, Any]] = [
        _fallback_assessment("Starting…"),
    ]
    status_store: list[str] = ["init"]

    worker = threading.Thread(
        target=_vlm_worker,
        kwargs={
            "stop": stop,
            "frame_lock": frame_lock,
            "latest_frame": latest_frame,
            "result_lock": result_lock,
            "assessment_store": assessment_store,
            "status_store": status_store,
            "interval_sec": max(0.5, float(args.vlm_interval_sec)),
            "call_vlm": call_vlm,
            "backend_name": backend_name,
        },
        name="vlm-worker",
        daemon=True,
    )
    worker.start()

    last_yolo = 0.0
    last_tracks: list[TrackedDetection] = []
    yolo_interval = max(0.05, float(args.yolo_interval_sec))

    fps_ema = 0.0
    prev_tick = time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("WARN: frame grab failed, retrying…", file=sys.stderr)
                time.sleep(0.05)
                continue

            with frame_lock:
                latest_frame[0] = frame.copy()

            now = time.monotonic()
            if now - last_yolo >= yolo_interval:
                last_yolo = now
                try:
                    last_tracks = detector.track(frame)
                except Exception as e:
                    print(f"WARN: YOLO track failed: {e}", file=sys.stderr)

            vis = frame.copy()
            _draw_tracks(vis, last_tracks)

            with result_lock:
                assessment = dict(assessment_store[0])
                st = status_store[0]

            tick = time.perf_counter()
            inst_fps = 1.0 / max(tick - prev_tick, 1e-6)
            prev_tick = tick
            fps_ema = inst_fps if fps_ema <= 0 else (0.9 * fps_ema + 0.1 * inst_fps)

            _draw_hud(vis, assessment, st, fps_ema)

            cv2.imshow(args.window_name, vis)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
    finally:
        stop.set()
        worker.join(timeout=5.0)
        cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
