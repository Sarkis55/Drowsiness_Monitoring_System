"""
dashboard_app.py — Sprint 5
----------------------------
Live drowsiness dashboard: serves the webcam feed plus real-time metrics
and the trained model's P(drowsy) to a browser page.

It reuses the SAME code as training, so the live features match what the
model was fitted on:
    features.py         per-frame metrics (EAR, PERCLOS, MAR, head pose)
    window_features.py  one feature row per 30s window
    the joblib bundle   the model, its feature list and its threshold

Architecture (one background thread, so the camera is opened once):
    capture thread  ->  frame -> MediaPipe -> FeatureTracker -> row buffer
                    ->  draws the overlay and keeps the latest JPEG
                    ->  every <stride>s, scores a window with the model
    GET  /            the dashboard page
    GET  /video_feed  MJPEG stream of the annotated frames
    WS   /ws/metrics  JSON metrics, pushed ~8x a second

Setup:
    pip install -r requirements.txt
    (features.py, window_features.py and static/index.html must sit
     beside this file; the model bundle comes from train_model.py)

Run:
    python dashboard_app.py --model results/drowsiness_model.joblib
    then open http://127.0.0.1:8000

Without --model (or if the file is missing) it still runs, using the
Sprint 1/2 rules instead of the model, and says so on the page.
"""

import argparse
import asyncio
import json
import math
import os
import threading
import time
import urllib.request
from collections import deque
from contextlib import asynccontextmanager

import cv2
import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from features import FeatureTracker
from window_features import window_features

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "face_landmarker.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)

# blendshapes the v2 feature set uses — must match extract_features.py
BLENDSHAPE_NAMES = ["eyeBlinkLeft", "eyeBlinkRight", "eyeSquintLeft", "eyeSquintRight",
                    "eyeWideLeft", "eyeWideRight", "eyeLookDownLeft", "eyeLookDownRight",
                    "jawOpen"]

EYE_POINTS = [362, 385, 387, 263, 373, 380, 33, 160, 158, 133, 153, 144]
MOUTH_POINTS = [13, 14, 61, 291]

HISTORY_SECONDS = 240          # per-frame rows kept (window + EAR baseline)
TRACE_SECONDS = 60             # how much of the probability trace the page draws
OPEN_EAR_PERCENTILE = 90       # must match build_windows.py
MIN_BASELINE_FRAMES = 150      # before this, the person-relative features stay off

# state bands shown on the page. "watch" is a presentation band just under
# the alert threshold — the model itself only has one decision point.
WATCH_FRACTION = 0.75          # watch starts at 75% of the threshold


def ensure_model_file():
    if not os.path.exists(MODEL_PATH):
        print("Downloading MediaPipe Face Landmarker model (one-time, ~4 MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Done.")
    return MODEL_PATH


class Monitor:
    """Owns the camera, the feature pipeline and the model. One instance."""

    def __init__(self, camera=0, stride=5.0, smooth=1, model_bundle=None, width=960,
                 show_overlay=False):
        self.camera_index = camera
        self.stride = stride
        self.smooth = max(1, int(smooth))
        self.target_width = width
        # the landmark dots are a debugging aid; off by default so the demo
        # shows a clean picture of the driver's face
        self.show_overlay = show_overlay

        self.bundle = model_bundle
        self.model = model_bundle["model"] if model_bundle else None
        self.feature_names = model_bundle["feature_names"] if model_bundle else []
        self.threshold = float(model_bundle["threshold"]) if model_bundle else 0.5
        wp = (model_bundle or {}).get("window_params") or {}
        self.window_seconds = float(wp.get("win_seconds", 30.0))
        self.model_name = (model_bundle or {}).get("model_name", "rules only")

        self.lock = threading.Lock()
        self.jpeg = None
        self.rows = deque()                       # per-frame dicts for windowing
        self.recent_probs = deque(maxlen=self.smooth)
        self.trace = deque()                      # (t, smoothed prob) for the page
        self.metrics = {}                         # latest per-frame metrics
        self.prob = None
        self.state = "waiting"
        self.last_score_t = -1e9
        self.fps = 0.0
        self.started = time.time()
        self.camera_ok = False
        self.error = None
        self._stop = threading.Event()
        self._thread = None
        self.tracker = FeatureTracker()

    # ---------------------------------------------------------------- lifecycle
    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)

    def recalibrate(self):
        with self.lock:
            self.tracker.reset_calibration()

    def set_overlay(self, on):
        with self.lock:
            self.show_overlay = bool(on)
        return self.show_overlay

    # ---------------------------------------------------------------- the loop
    def _run(self):
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            options = mp_vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=ensure_model_file()),
                running_mode=mp_vision.RunningMode.VIDEO,
                num_faces=1,
                output_face_blendshapes=True,
            )
            landmarker = mp_vision.FaceLandmarker.create_from_options(options)
        except Exception as e:                                   # noqa: BLE001
            with self.lock:
                self.error = f"Could not start MediaPipe: {e}"
            return

        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            with self.lock:
                self.error = (f"Could not open camera {self.camera_index}. "
                              f"Close other apps using it, or pass --camera 1.")
            landmarker.close()
            return

        with self.lock:
            self.camera_ok = True
        t0 = time.time()
        last_ms = -1
        prev = t0

        while not self._stop.is_set():
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.05)
                continue

            frame = cv2.flip(frame, 1)
            if frame.shape[1] > self.target_width:
                scale = self.target_width / frame.shape[1]
                frame = cv2.resize(frame, (self.target_width, int(frame.shape[0] * scale)))
            h, w = frame.shape[:2]
            now = time.time()
            t_sec = now - t0

            ts_ms = max(int(t_sec * 1000), last_ms + 1)
            last_ms = ts_ms
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts_ms)

            row = {"t_sec": t_sec, "face_detected": 0}
            metrics = None
            if result.face_landmarks:
                landmarks = result.face_landmarks[0]
                with self.lock:
                    metrics = self.tracker.compute(landmarks, w, h, now=t_sec)
                row["face_detected"] = 1
                row.update({k: v for k, v in metrics.items() if k != "timestamp"})
                if result.face_blendshapes:
                    scores = {c.category_name: c.score for c in result.face_blendshapes[0]}
                    for name in BLENDSHAPE_NAMES:
                        if name in scores:
                            row[f"bs_{name}"] = float(scores[name])
                if self.show_overlay:
                    self._draw_overlay(frame, landmarks, w, h)
            else:
                cv2.putText(frame, "No face detected", (16, 32),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 80, 255), 2)

            ok_jpeg, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            dt = now - prev
            prev = now

            with self.lock:
                if ok_jpeg:
                    self.jpeg = buf.tobytes()
                self.rows.append(row)
                cutoff = t_sec - HISTORY_SECONDS
                while self.rows and self.rows[0]["t_sec"] < cutoff:
                    self.rows.popleft()
                if metrics is not None:
                    self.metrics = metrics
                self.fps = (0.9 * self.fps + 0.1 / dt) if dt > 0 and self.fps else (
                    1.0 / dt if dt > 0 else 0.0)

            if t_sec - self.last_score_t >= self.stride:
                self.last_score_t = t_sec
                self._score_window(t_sec)

        cap.release()
        landmarker.close()

    # ------------------------------------------------------------- the overlay
    def _draw_overlay(self, frame, landmarks, w, h):
        colour = {"alert": (140, 220, 110), "watch": (60, 190, 250),
                  "drowsy": (90, 90, 250)}.get(self.state, (200, 200, 200))
        for idx in EYE_POINTS:
            cv2.circle(frame, (int(landmarks[idx].x * w), int(landmarks[idx].y * h)),
                       2, colour, -1)
        for idx in MOUTH_POINTS:
            cv2.circle(frame, (int(landmarks[idx].x * w), int(landmarks[idx].y * h)),
                       2, (230, 170, 110), -1)
        if getattr(self.tracker, "nose_line", None) is not None:
            (x0, y0), (x1, y1) = self.tracker.nose_line
            cv2.line(frame, (int(x0), int(y0)), (int(x1), int(y1)), (60, 200, 250), 2)

    # --------------------------------------------------------------- the model
    def _ear_open_level(self, df):
        """The person's own eyes-open EAR, the live equivalent of the
        per-video 90th percentile build_windows.py uses in training.

        Until a face has been detected at all, the buffered rows carry only
        t_sec and face_detected, so there is no "ear" column to read.
        """
        if "ear" not in df.columns:
            return None
        ear = pd.to_numeric(df["ear"], errors="coerce").dropna()
        if len(ear) < MIN_BASELINE_FRAMES:
            return None
        return float(np.percentile(ear.to_numpy(), OPEN_EAR_PERCENTILE))

    def _score_window(self, t_sec):
        with self.lock:
            rows = list(self.rows)
        if not rows:
            return
        df = pd.DataFrame(rows)
        window = df[df["t_sec"] > t_sec - self.window_seconds]
        if len(window) < 10:
            return

        feats = window_features(window, self.window_seconds,
                                ear_open_level=self._ear_open_level(df))
        if feats is None:                       # face missing for most of the window
            with self.lock:
                self.state = "no_face"
            return

        if self.model is not None:
            x = pd.DataFrame([{name: feats.get(name, np.nan) for name in self.feature_names}])
            prob = float(self.model.predict_proba(x)[0, 1])
        else:
            # fallback: the Sprint 1 rule, expressed as a pseudo-probability
            prob = min(1.0, float(feats.get("closure_max_dur") or 0.0) / 1.0)

        with self.lock:
            self.recent_probs.append(prob)
            smoothed = float(np.mean(self.recent_probs))
            self.prob = smoothed
            self.state = self._band(smoothed)
            self.trace.append((t_sec, smoothed))
            while self.trace and self.trace[0][0] < t_sec - TRACE_SECONDS:
                self.trace.popleft()

    def _band(self, prob):
        if prob >= self.threshold:
            return "drowsy"
        if prob >= self.threshold * WATCH_FRACTION:
            return "watch"
        return "alert"

    # ------------------------------------------------------------- the payload
    def snapshot(self):
        with self.lock:
            m = dict(self.metrics)
            prob = self.prob
            state = self.state
            trace = [round(p, 3) for _, p in self.trace]
            fps = self.fps
            error = self.error
            camera_ok = self.camera_ok
            n_rows = len(self.rows)

        def num(key, digits=2):
            v = m.get(key)
            return None if v is None or (isinstance(v, float) and math.isnan(v)) \
                else round(float(v), digits)

        calibrating = bool(m.get("calibrating"))
        warmup = max(0.0, min(1.0, n_rows / max(MIN_BASELINE_FRAMES, 1)))
        return {
            "error": error,
            "camera_ok": camera_ok,
            "show_overlay": self.show_overlay,
            "state": state,
            "prob": None if prob is None else round(prob, 3),
            "threshold": self.threshold,
            "model_name": self.model_name,
            "window_seconds": self.window_seconds,
            "smooth": self.smooth,
            "calibrating": calibrating,
            "calibration_progress": num("calibration_progress", 2) or 0.0,
            "baseline_progress": round(warmup, 2),
            "face": bool(m) and state != "no_face",
            "fps": round(fps, 1),
            "uptime": int(time.time() - self.started),
            "trace": trace,
            "metrics": {
                "ear": num("ear", 3),
                "perclos": num("perclos", 3),
                "mar": num("mar", 3),
                "blink_rate": num("blink_rate_per_min", 1),
                "blink_duration": num("avg_blink_duration_sec", 2),
                "pitch": num("head_pitch_delta", 0),
                "drooping": bool(m.get("head_drooping")),
                "yawning": bool(m.get("yawning")),
            },
        }


def build_app(monitor):
    @asynccontextmanager
    async def lifespan(_app):
        yield
        monitor.stop()                      # release the camera on shutdown

    app = FastAPI(title="Drowsiness Dashboard", lifespan=lifespan)

    # serves everything in static/ — the page needs static/alert.wav for the chime
    app.mount("/static", StaticFiles(directory=os.path.join(HERE, "static")), name="static")

    @app.get("/")
    def index():
        return FileResponse(os.path.join(HERE, "static", "index.html"))

    @app.get("/video_feed")
    def video_feed():
        def frames():
            boundary = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
            while True:
                with monitor.lock:
                    jpeg = monitor.jpeg
                if jpeg:
                    yield boundary + jpeg + b"\r\n"
                time.sleep(1 / 25)
        return StreamingResponse(frames(),
                                 media_type="multipart/x-mixed-replace; boundary=frame")

    @app.post("/overlay")
    def overlay(on: bool = True):
        return {"show_overlay": monitor.set_overlay(on)}

    @app.post("/recalibrate")
    def recalibrate():
        monitor.recalibrate()
        return {"ok": True}

    @app.websocket("/ws/metrics")
    async def ws_metrics(ws: WebSocket):
        await ws.accept()
        try:
            while True:
                await ws.send_text(json.dumps(monitor.snapshot()))
                await asyncio.sleep(1 / 8)
        except (WebSocketDisconnect, RuntimeError):
            pass

    return app


def resolve_model(path):
    """Where to look for the trained model.

    static/ and face_landmarker.task are found beside this script, so the
    model should be too — otherwise starting the server from the parent
    folder silently falls back to the rules with no visible error.
    """
    if path is None:                                   # not passed at all
        return os.path.join(HERE, "results", "drowsiness_model.joblib")
    if not path:                                       # --model "" means rules only
        return ""
    if os.path.isabs(path) or os.path.exists(path):
        return path
    beside = os.path.join(HERE, path)                  # try beside the script
    return beside if os.path.exists(beside) else path


def load_bundle(path):
    if not path:
        return None
    if not os.path.exists(path):
        print(f"No model at {path} — falling back to the Sprint 1/2 rules.")
        return None
    import joblib
    bundle = joblib.load(path)
    print(f"Loaded {bundle.get('model_name')} | threshold {bundle.get('threshold')} | "
          f"{len(bundle.get('feature_names', []))} features | "
          f"window {bundle.get('window_params', {}).get('win_seconds')}s")
    return bundle


def main():
    ap = argparse.ArgumentParser(description="Live drowsiness dashboard")
    ap.add_argument("--model", default=None,
                    help="joblib bundle from train_model.py. Defaults to "
                         "results/drowsiness_model.joblib beside this script, so the "
                         "folder runs from anywhere. Pass '' to use the rules alone.")
    ap.add_argument("--camera", type=int, default=0, help="webcam index (default 0)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--stride", type=float, default=5.0,
                    help="seconds between model scores (default 5)")
    ap.add_argument("--overlay", action="store_true",
                    help="start with the face landmark dots drawn on the video "
                         "(they can also be toggled from the page)")
    ap.add_argument("--smooth", type=int, default=1,
                    help="average the probability over this many scored windows "
                         "(1 = off). Cuts false alarms at the cost of lag.")
    args = ap.parse_args()

    monitor = Monitor(camera=args.camera, stride=args.stride, smooth=args.smooth,
                      show_overlay=args.overlay,
                      model_bundle=load_bundle(resolve_model(args.model)))
    monitor.start()
    print(f"\n  Dashboard:  http://{args.host}:{args.port}\n")
    uvicorn.run(build_app(monitor), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
