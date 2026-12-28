# Object Detection (Web UI + YOLO11n)

A live object detector with a **Flask web UI**, built on OpenCV and the pretrained
**YOLO11n** model from Ultralytics. Run detection from your browser using an
uploaded video or your webcam.

## What objects are detected

**All 80 COCO classes** shipped with YOLO11n — nothing is filtered out:
person, bicycle, car, motorcycle, airplane, bus, train, truck, boat, traffic
light, bird, cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe,
backpack, umbrella, handbag, tie, suitcase, frisbee, skis, snowboard, sports
ball, kite, baseball bat/glove, skateboard, surfboard, tennis racket, bottle,
wine glass, cup, fork, knife, spoon, bowl, banana, apple, sandwich, orange,
broccoli, carrot, hot dog, pizza, donut, cake, chair, couch, potted plant,
bed, dining table, toilet, tv, laptop, mouse, remote, keyboard, cell phone,
microwave, oven, toaster, sink, refrigerator, book, clock, vase, scissors,
teddy bear, hair drier, toothbrush.

Each class gets a stable color (derived from its id) used for its bounding
box, its label, and its row in the sidebar.

## How it works

```
Video file / webcam
   ↓
YOLO11n pretrained model (80 classes, conf >= 0.35)
   ↓
Bounding boxes + confidence, one color per class
   ↓
Live counts per class in the browser
```

## Project structure

```
object-detection/
├── app.py             Flask web app (UI + API)
├── detect.py          CLI version / shared detection helpers
├── templates/
│   └── index.html     Web UI
├── uploads/           uploaded videos
├── requirements.txt
├── README.md
└── models/            (yolo11n.pt is downloaded here on first run)
```

## How to install dependencies

```powershell
cd object-detection
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## How to run the web UI

```powershell
python app.py
```

Then open **http://127.0.0.1:5000** in your browser.

Two modes are available:

- **Upload Video** — pick a video file (`mp4`, `avi`, `mov`, `mkv`, `webm`).
  The server streams annotated frames back with `multipart/x-mixed-replace`
  (MJPEG) and the sidebar counts update live. Videos loop until you press
  **Stop**.
- **Webcam** — the browser captures frames, sends them to `POST /detect`, and
  displays the annotated image with counts. Nothing is sent anywhere else; the
  server runs on `127.0.0.1`.

The sidebar lists classes with live counts and a running total. Classes with
count 0 are hidden by default — only objects actually in the frame appear.
Use the **Detected only / All classes** toggle to show the full 80-class list
(dimmed when empty), e.g.

```
person: 4
car: 8
bus: 1
traffic light: 3
```

### API endpoints

| Method | Path         | Purpose                                     |
|--------|--------------|---------------------------------------------|
| GET    | `/`          | Web UI                                      |
| POST   | `/upload`    | Upload a video file, returns the stream URL |
| GET    | `/video_feed`| MJPEG stream of annotated frames            |
| POST   | `/detect`    | Annotate a single base64 JPEG frame         |
| GET    | `/stats`     | Current counts as JSON                      |
| POST   | `/stop`      | Stop the video stream                       |

## How to run the CLI version (optional)

```powershell
python detect.py --source 0
```

Options:

| Flag         | Default | Description                                                        |
|--------------|---------|--------------------------------------------------------------------|
| `--source`   | (required) | Webcam index (`0`) or video file path                           |
| `--classes`  | `all`   | Comma separated class names/ids, e.g. `person,car,dog` or `0,2,16` |
| `--conf`     | `0.35`  | Confidence threshold                                               |

```powershell
# all 80 classes
python detect.py --source test-video.mp4

# only some classes
python detect.py --source 0 --classes person,bicycle,car --conf 0.5
```

A window opens showing the feed with:

- Bounding boxes around detected objects
- Class name + confidence score on each box (e.g. `car 87%`)
- A live counter panel in the top-left corner listing the classes seen in the
  current frame

Press **q** while the window is focused to stop. `Ctrl+C` also works.

## No training

This project **does not train any model** and uses **no dataset**. It loads the
publicly available pretrained YOLO11n weights and runs inference only.
