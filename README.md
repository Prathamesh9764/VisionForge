# VisionForge

A real-time object detection app with a **Flask web UI** and **CLI**, built on OpenCV and the pretrained **YOLO11n** model from Ultralytics. Detect objects live from your webcam or uploaded video files directly in the browser.

## Features

- **Pretrained YOLO11n inference** — no training or custom dataset required (`models/yolo11n.pt` is included and auto-downloaded if missing)
- **80 COCO classes** — detects common objects including `person`, `car`, `bus`, `bicycle`, `traffic light`, `stop sign`, `school bag`, `bottle`, `cup`, `laptop`, `cell phone`, `cat`, `dog`, and more
- **Two web modes**:
  - **Upload Video** — upload `.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`, or `.m4v` files (up to 500 MB). Annotated frames stream back via MJPEG (`multipart/x-mixed-replace`) and loop until stopped.
  - **Webcam** — captures frames in the browser, sends them to `POST /detect`, and renders annotated output with live per-class counts.
- **Video library management** — list uploaded videos, inspect frame count/duration, replay, or delete them from the UI.
- **Adjustable inference size** — switch between `320`, `416`, and `640` (`imgsz`) to balance speed and accuracy.
- **Stable per-class colors** — each class gets a consistent color across bounding boxes, labels, and sidebar counters.
- **Live counts & FPS** — sidebar displays detected classes with running totals (with a **Detected only / All classes** toggle).
- **Optional CLI runner** — run detection directly in an OpenCV window with custom class filtering and confidence thresholds.

> **Notes on class labels:** Class `6` (`train`) is intentionally ignored (`IGNORE_CLASS_IDS = {6}`) to avoid false bus classifications at low resolution, and class `24` (`backpack`) is labeled `school bag`.

## How it works

```
Video file / Webcam
   ↓
YOLO11n pretrained model (conf >= 0.35, imgsz: 320 / 416 / 640)
   ↓
Bounding boxes + confidence labels (stable color per class)
   ↓
Live counts & FPS in the browser
```

## Project structure

```
VisionForge/
├── app.py             Flask web app (UI + API, port 6070)
├── detect.py          CLI runner and shared detection helpers
├── models/
│   └── yolo11n.pt     Pretrained YOLO11n weights
├── templates/
│   └── index.html     Web UI
├── videos/            Uploaded video storage (gitignored, created on startup)
├── requirements.txt   Python dependencies
└── README.md
```

## Setup & Installation

```powershell
git clone https://github.com/Prathamesh9764/VisionForge.git
cd VisionForge

python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If you have a slow connection and `torch` times out during installation, use a longer timeout and more retries:

```powershell
pip install --default-timeout=300 --retries 10 -r requirements.txt
```

## Running the Web UI

```powershell
python app.py
```

Open **http://127.0.0.1:6070** in your browser.

The server binds to `0.0.0.0:6070` and warms up YOLO11n across the supported image sizes (`320`, `416`, `640`) in a background thread on startup.

## API Endpoints

| Method   | Path                     | Purpose                                                                 |
|----------|--------------------------|-------------------------------------------------------------------------|
| `GET`    | `/`                      | Web UI                                                                  |
| `POST`   | `/upload`                | Upload a video file (max 500 MB) and return the stream URL              |
| `GET`    | `/api/videos`            | List uploaded videos                                                    |
| `GET`    | `/api/video-info/<name>` | Get frame count and duration for an uploaded video                      |
| `DELETE` | `/api/videos?name=...`   | Delete an uploaded video                                                |
| `GET`    | `/video_feed`            | MJPEG stream of annotated frames (supports optional `?file=<name>`)     |
| `POST`   | `/detect`                | Annotate a single base64-encoded image frame and return counts          |
| `POST`   | `/config`                | Update inference image size (`imgsz`: `320`, `416`, or `640`)           |
| `GET`    | `/stats`                 | Current counts, active source name, FPS, and `imgsz` as JSON            |
| `POST`   | `/stop`                  | Stop the active video stream                                            |

## Running the CLI (Optional)

```powershell
python detect.py --source 0
```

### CLI Options

| Flag        | Default    | Description                                                         |
|-------------|------------|---------------------------------------------------------------------|
| `--source`  | (required) | Webcam index (e.g. `0`) or path to a video file                     |
| `--classes` | `all`      | Comma-separated class names or IDs (e.g. `person,car` or `0,2,16`)  |
| `--conf`    | `0.35`     | Confidence threshold                                                |

### Examples

```powershell
# Detect all classes on a video file
python detect.py --source test-video.mp4

# Detect only specific classes on webcam with higher confidence
python detect.py --source 0 --classes person,bicycle,car --conf 0.5
```

Press **q** while the window is focused (or `Ctrl+C` in the terminal) to quit.

## No Training Required

VisionForge runs **inference only** using publicly available pretrained **YOLO11n** weights from Ultralytics.
