# VisionForge

A real-time object detection app with a **Flask web UI** and **CLI**, built on OpenCV and the pretrained **YOLO11n** model from Ultralytics. Detect objects live from your webcam or uploaded video files directly in the browser.

## Screenshots

### Console (Light Mode)
![Command Console - Light Mode](screenshots/console-light.png)

### Console (Dark Mode)
![Command Console - Dark Mode](screenshots/console-dark.png)

### Saved Videos
![Saved Videos](screenshots/videos-light.png)

### Detection Classes (Dark Mode)
![Detection Classes - Dark Mode](screenshots/classes-dark.png)

## Features

- **Pretrained YOLO11n inference** — no training or custom dataset required (`models/yolo11n.pt` is included and auto-downloaded if missing)
- **80 COCO classes** — detects common objects including `person`, `car`, `bus`, `bicycle`, `traffic light`, `stop sign`, `school bag`, `bottle`, `cup`, `laptop`, `cell phone`, `cat`, `dog`, and more
- **Modern web UI workspace** — single-scroller inset shell with a collapsible sidebar rail (`252px` ↔ `74px`, mobile slide-over drawer), 3-column sticky top bar, and a PostHog-inspired light/dark theme (`#d3dac6` sage / `#111111` matte dark with `#cd8407` amber accents)
- **Five integrated views**:
  - **Console** — KPI summary cards (detected objects, inference FPS ring, saved videos, active classes ring), video selection/drag-and-drop upload, live counts, and inference viewport
  - **Live Feed** — focused full-width stream viewport
  - **Videos** — card-wrapped data table with search, format/status filters, size share gauges, pagination, **Inspect** metadata modal, and **Delete** confirmation modal
  - **Classes** — searchable table of all COCO classes with live counts, status pills, gauges, pagination, and **Export CSV**
  - **Settings** — switch inference resolution (`320`, `416`, `640` px via `POST /config`) and toggle Day/Night theme
- **Command palette & motion** — `Ctrl/⌘ + K` shared-element morphing search across views, quick actions, videos, and classes; circular-ripple Day/Night theme toggle using the View Transitions API; respects `prefers-reduced-motion`
- **Two inference backends**:
  - **Video stream** — upload `.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`, or `.m4v` files (up to 500 MB) and stream annotated frames via MJPEG (`multipart/x-mixed-replace`)
  - **Frame API** — `POST /detect` annotates base64-encoded image frames and returns per-class counts
- **Stable per-class colors** — each class gets a consistent color across bounding boxes, labels, and counters
- **Optional CLI runner** — run detection directly in an OpenCV window with custom class filtering and confidence thresholds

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

### Keyboard Shortcuts

| Shortcut | Action |
|----------|--------|
| `Ctrl + K` / `⌘ + K` | Open or close the command palette |
| `↑` / `↓` | Navigate search results |
| `Enter` | Run selected command or open item |
| `Escape` | Close command palette, modal, or mobile drawer |

### Sample Test Videos

You can drop any `.mp4` (or `.avi`, `.mov`, `.mkv`, `.webm`, `.m4v`) into `videos/` or upload via the UI. Two lightweight samples from Intel IoT DevKit work well for testing:

```powershell
Invoke-WebRequest -Uri "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/car-detection.mp4" -OutFile "videos\car-detection.mp4"
Invoke-WebRequest -Uri "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/person-bicycle-car-detection.mp4" -OutFile "videos\person-bicycle-car-detection.mp4"
```

## API Endpoints

| Method   | Path                     | Purpose                                                                 |
|----------|--------------------------|-------------------------------------------------------------------------|
| `GET`    | `/`                      | Web UI                                                                  |
| `POST`   | `/api/upload`            | Upload a video file (max 500 MB) and return the stream URL              |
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
