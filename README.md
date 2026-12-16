# Drowsiness Monitoring System
#### By Sarkis Shil-Gevorkyan

---- 

A real-time drowsiness monitor that watches a driver through a webcam, scores how drowsy they look, and sounds an alarm before they nod off.
 
Built as a graduate capstone project over five Agile sprints. It combines classical computer vision signals (eye aspect ratio, PERCLOS, yawning, head pose) with a Random Forest trained on the UTA-RLDD real-life drowsiness dataset. It serves the whole thing as a live web dashboard.

## What it does
 
Point a webcam at a person and open the dashboard. You get:
 
- **Live video** with a status-coloured border — green for alert, blue for watch, red for drowsy
- **A P(drowsy) dial** updated every 5 seconds from a rolling 30-second window
- **Six metric tiles** — EAR, PERCLOS, MAR, blink rate, head pitch, head yaw
- **A 60-second trace** of the probability over time
- **A chime** when drowsiness is first detected, and an **escalating looping alarm** above P = 0.95 that keeps going until the driver is properly awake
- **A landmark overlay toggle**, so you can show the tracking dots when explaining the system and hide them when demoing it
 
The model runs on CPU at 20–30 fps on an M2 MacBook. No GPU needed anywhere in the live path.
 
---
 
## Results
 
Evaluated with **person-wise cross-validation** across 60 subjects — every person appears in either training or test, never both.
 
| Metric | Value |
|---|---|
| ROC-AUC | **0.801** (±0.045, bootstrap over people) |
| Accuracy | 0.735 |
| Recall (drowsy caught) | 0.615 |
| False-alarm rate | 0.148 |
| One-line EAR rule, same split | 0.517 accuracy |
 
The headline number is **73% accuracy on people the model has never seen**, against a 51.7% baseline from a single hand-tuned EAR threshold. Threshold tuning inside nested CV cut the false-alarm rate from ~26% to ~15% at no cost to accuracy.
 
These are deliberately unflattering numbers. Published results on this dataset that report 90%+ are usually splitting windows randomly, which leaks the same face into train and test. 

## Quick start (just run the demo)
 
Everything the live system needs is in `Run/`. Nothing else in the repo is required.
 
```bash
cd Run
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python dashboard_app.py
```
 
Then open **http://127.0.0.1:8000**.
 
On first launch, it downloads the MediaPipe Face Landmarker model (~4 MB, one-time). The terminal goes quiet after a few MediaPipe init lines — that's normal; the server logs at `warning` level and prints nothing per request.
 
**Give it about 45 seconds before the reading means anything:** head pose calibrates over the first 3 seconds, the person-relative eye features need 150 frames of detected face, and the model scores a 30-second window. Sit normally and face forward while it settles.

----

## How it works
 
```
webcam frame
    ↓
MediaPipe Face Landmarker  (478 3D landmarks + 52 blendshapes)
    ↓
features.py                per-frame metrics
    ├── EAR (6-point, both eyes)       ├── head pitch / yaw / roll via solvePnP
    ├── PERCLOS (45s rolling)          ├── blink rate + mean duration
    └── MAR → yawn flag                └── head droop / turn flags (hysteresis)
    ↓
window_features.py         30s window → 44 aggregate features
    ↓
RandomForest               P(drowsy)
    ↓
dashboard: dial, tiles, trace, chime, alarm
```
 
**Per-frame features** come from `features.py`, which is shared verbatim between the offline extraction pipeline and the live dashboard. That matters — if the live system computed EAR even slightly differently than training did, the model would be scoring a distribution it has never seen.
 
**Windowing** is 30 seconds with a 15-second stride and a 45-second warmup discarded at the start of each video. Drowsiness isn't a per-frame property; a single closed-eye frame is a blink, and only the pattern across tens of seconds carries signal.
 
**Person-relative features.** Some people have naturally narrow eyes. Alongside the raw EAR features, each window also carries features expressed relative to that person's own eyes-open baseline (the 90th percentile of their EAR), so "closed for this person" doesn't mean "closed for the average person."
 
**Head pose** is estimated with `cv2.solvePnP` on six landmarks rather than MediaPipe's facial transformation matrix. The matrix was being read with the wrong axis and handedness conventions, which made droop and yaw unreliable. The solvePnP version was validated against synthetic poses to within 0.1°.
 
**Hysteresis everywhere.** Separate trigger and release thresholds on the head-droop flag and on the alarm (fires at 0.95, releases at 0.92) stop the state from chattering when the probability sits right on a boundary.
 
---
 
## Repository layout
 
```
.
├── Run/                      ← self-contained live demo
│   ├── dashboard_app.py        FastAPI server, camera thread, MJPEG + WebSocket
│   ├── features.py             per-frame metrics  (copy of pipeline/features.py)
│   ├── window_features.py      window aggregation (copy of pipeline/window_features.py)
│   ├── requirements.txt
│   ├── static/
│   │   ├── index.html          the dashboard
│   │   ├── alert.wav           chime
│   │   └── alarm.wav           looping critical alarm
│   └── results/
│       └── drowsiness_model.joblib
│
├── ML/                 ← raw video → trained model
│   ├── extract_features.py     videos → per-frame CSVs
│   ├── build_windows.py        CSVs → windows.csv
│   ├── train_model.py          windows.csv → model + report
│   ├── features.py             source of truth
│   └── window_features.py      source of truth

```

## Dataset
 
[**UTA-RLDD**](https://sites.google.com/view/utarldd/home) — University of Texas at Arlington Real-Life Drowsiness Dataset. Around 30 hours of RGB video from 60 healthy participants, one video each for alertness, low vigilance, and drowsiness, for 180 videos totalling 111.3 GB. Recorded indoors on assorted phone and web cameras; subjects wear glasses in 21 of the 180 videos and have considerable facial hair in 72.

## Requirements
 
Python 3.10+. Full list in `Run/requirements.txt`:
 
```
opencv-python>=4.8,<5
mediapipe==0.10.35        # 1.0.x crashes on macOS (Metal service unavailable)
numpy>=1.24,<3
pandas>=2.0
scikit-learn>=1.3
joblib>=1.3
matplotlib>=3.7
fastapi>=0.110
uvicorn>=0.27
websockets>=12            # uvicorn needs this or /ws/metrics returns 404
```
 
Both pins carry a comment for a reason — they were each a debugging session.
 
---
 
## Acknowledgements
 
Dataset by Ghoddoosian, Galib and Athitsos at the Vision-Learning-Mining Lab, UT Arlington. Face landmarks by [MediaPipe](https://ai.google.dev/edge/mediapipe). EAR formula from Soukupová & Čech, *Real-Time Eye Blink Detection using Facial Landmarks* (2016).
