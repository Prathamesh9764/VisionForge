import base64
import threading
import time
import uuid
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request, url_for
from werkzeug.utils import secure_filename

from detect import (
    CONF_THRESHOLD,
    COCO_CLASS_NAMES,
    class_color,
    draw_detections,
    hex_color,
    load_model,
)


ROOT = Path(__file__).resolve().parent
VIDEOS_DIR = ROOT / "videos"

ALLOWED_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
JPEG_PARAMS = [cv2.IMWRITE_JPEG_QUALITY, 80]

VIDEOS_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024
app.config["TEMPLATES_AUTO_RELOAD"] = True

_model = None
_model_lock = threading.Lock()
_infer_lock = threading.Lock()

ZERO_COUNTS = {name: 0 for name in COCO_CLASS_NAMES.values()}

CLASS_META = [
    {
        "id": cls_id,
        "name": name,
        "color": hex_color(class_color(cls_id)),
    }
    for cls_id, name in COCO_CLASS_NAMES.items()
]

IMG_SIZE_OPTIONS = (320, 416, 640)
DEFAULT_IMGSZ = 640

SETTINGS = {"imgsz": DEFAULT_IMGSZ}

VIDEO = {
    "path": None,
    "name": None,
    "stop": False,
    "counts": dict(ZERO_COUNTS),
    "fps": 0.0,
}


def sanitize_imgsz(value):
    try:
        size = int(value)
    except (TypeError, ValueError):
        return DEFAULT_IMGSZ

    size = max(IMG_SIZE_OPTIONS[0], min(IMG_SIZE_OPTIONS[-1], size))

    return min(IMG_SIZE_OPTIONS, key=lambda option: abs(option - size))


def get_model():
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                _model = load_model()
    return _model


def run_inference(frame, imgsz=None):
    model = get_model()
    with _infer_lock:
        results = model(
            frame,
            conf=CONF_THRESHOLD,
            imgsz=imgsz or SETTINGS["imgsz"],
            verbose=False,
        )
        counts = draw_detections(frame, results[0].boxes)
    return counts


def encode_jpeg(frame):
    ok, buf = cv2.imencode(".jpg", frame, JPEG_PARAMS)
    if not ok:
        raise ValueError("Could not encode frame")
    return buf.tobytes()


def warm_up():
    try:
        model = get_model()
        dummy = np.zeros((640, 640, 3), dtype=np.uint8)

        with _infer_lock:
            for size in IMG_SIZE_OPTIONS:
                model(dummy, imgsz=size, verbose=False)

        print("Model ready.")
    except Exception as exc:
        print(f"Model warm-up failed: {exc}")


threading.Thread(target=warm_up, daemon=True).start()


@app.after_request
def no_cache_html(response):
    if response.mimetype == "text/html":
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    return response


@app.route("/")
def index():
    return render_template(
        "index.html", classes=CLASS_META, conf=CONF_THRESHOLD
    )


def safe_video_name(raw):
    """Basename-only filename; returns '' when the extension is not allowed."""
    base = Path(str(raw or "").replace("\\", "/")).name.strip()
    ext = Path(base).suffix.lower()

    if ext not in ALLOWED_EXTS:
        return ""

    stem = Path(base).stem.strip()

    if not stem or stem in (".", "..") or any(ord(c) < 32 for c in stem):
        stem = secure_filename(stem)

    if not stem:
        stem = uuid.uuid4().hex

    return stem + ext


def unique_path(path):
    """Keep the original name; add ' (1)', ' (2)'... on duplicates."""
    if not path.exists():
        return path

    i = 1

    while True:
        candidate = path.with_name(f"{path.stem} ({i}){path.suffix}")
        if not candidate.exists():
            return candidate
        i += 1


def resolve_video(name):
    """Safely map a client-supplied filename to a file inside videos/."""
    fname = safe_video_name(name)

    if not fname:
        return None

    path = (VIDEOS_DIR / fname).resolve()

    if path.parent != VIDEOS_DIR.resolve() or not path.is_file():
        return None

    return path


def list_videos():
    if not VIDEOS_DIR.is_dir():
        return []

    videos = [
        {"name": p.name, "size": p.stat().st_size}
        for p in VIDEOS_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in ALLOWED_EXTS
    ]

    videos.sort(key=lambda v: v["name"].lower())
    return videos


@app.post("/api/upload")
def upload():
    file = request.files.get("video")

    if file is None or not file.filename:
        return jsonify(ok=False, error="No video file selected."), 400

    name = safe_video_name(file.filename)

    if not name:
        return jsonify(
            ok=False,
            error=f"Unsupported format. Use: {', '.join(sorted(ALLOWED_EXTS))}",
        ), 400

    path = unique_path(VIDEOS_DIR / name)
    file.save(path)

    VIDEO["path"] = path
    VIDEO["name"] = path.name
    VIDEO["stop"] = False
    VIDEO["counts"] = dict(ZERO_COUNTS)

    return jsonify(
        ok=True,
        url=url_for("video_feed"),
        name=path.name,
        size=path.stat().st_size,
        videos=list_videos(),
    )


@app.get("/api/videos")
def api_videos():
    return jsonify(ok=True, videos=list_videos())


@app.get("/api/video-info/<name>")
def api_video_info(name):
    path = resolve_video(name)

    if path is None:
        return jsonify(ok=False, error="Video not found."), 404

    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        return jsonify(ok=False, error="Could not open video."), 500

    frames = max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0), 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
    cap.release()

    duration = round(frames / fps, 1) if frames and fps > 0 else 0.0

    return jsonify(ok=True, frames=frames, duration=duration)


@app.delete("/api/videos")
def api_delete_video():
    path = resolve_video(request.args.get("name", ""))

    if path is None:
        return jsonify(ok=False, error="Video not found."), 404

    if VIDEO.get("path") and Path(VIDEO["path"]).name == path.name:
        VIDEO["stop"] = True

    try:
        path.unlink()
    except OSError as exc:
        return jsonify(ok=False, error=f"Could not delete video: {exc}"), 500

    return jsonify(ok=True, videos=list_videos())


@app.get("/video_feed")
def video_feed():
    name = request.args.get("file")

    if name:
        path = resolve_video(name)

        if path is None:
            return jsonify(ok=False, error="Video not found."), 404

        VIDEO["path"] = path
        VIDEO["name"] = path.name

    path = VIDEO.get("path")

    if path is None or not Path(path).exists():
        return jsonify(ok=False, error="No video uploaded yet."), 404

    VIDEO["stop"] = False

    def generate():
        cap = cv2.VideoCapture(str(path))

        if not cap.isOpened():
            return

        fps = cap.get(cv2.CAP_PROP_FPS)

        if not fps or fps <= 0 or fps > 120:
            fps = 30.0

        delay = 1.0 / fps
        failed_reads = 0
        sent = 0
        window_start = time.monotonic()
        next_due = window_start

        try:
            while not VIDEO["stop"]:
                ret, frame = cap.read()

                if not ret:
                    failed_reads += 1

                    if failed_reads > 2:
                        break

                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue

                failed_reads = 0

                counts = run_inference(frame)
                VIDEO["counts"] = {
                    n: counts.get(n, 0) for n in ZERO_COUNTS
                }

                try:
                    payload = encode_jpeg(frame)
                except ValueError:
                    continue

                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + payload + b"\r\n"
                )

                sent += 1
                now = time.monotonic()
                elapsed = now - window_start

                if elapsed >= 2.0:
                    VIDEO["fps"] = round(sent / elapsed, 1)
                    sent = 0
                    window_start = now

                next_due += delay

                if next_due > now:
                    time.sleep(min(next_due - now, delay))
                else:
                    next_due = now
        finally:
            cap.release()
            VIDEO["counts"] = dict(ZERO_COUNTS)
            VIDEO["fps"] = 0.0

    return Response(
        generate(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.post("/stop")
def stop_video():
    VIDEO["stop"] = True
    VIDEO["counts"] = dict(ZERO_COUNTS)
    return jsonify(ok=True)


@app.post("/config")
def config():
    payload = request.get_json(silent=True) or {}
    SETTINGS["imgsz"] = sanitize_imgsz(payload.get("imgsz"))
    return jsonify(ok=True, imgsz=SETTINGS["imgsz"])


@app.get("/stats")
def stats():
    return jsonify(
        ok=True,
        counts=VIDEO["counts"],
        source=VIDEO.get("name"),
        fps=VIDEO.get("fps", 0.0),
        imgsz=SETTINGS["imgsz"],
    )


@app.post("/detect")
def detect_frame():
    payload = request.get_json(silent=True) or {}
    data = payload.get("image") or ""

    if "," in data:
        data = data.split(",", 1)[1]

    try:
        raw = base64.b64decode(data)
        arr = np.frombuffer(raw, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:
        frame = None

    if frame is None:
        return jsonify(ok=False, error="Could not decode image."), 400

    try:
        counts = run_inference(frame, imgsz=sanitize_imgsz(payload.get("imgsz")))
        payload_jpg = encode_jpeg(frame)
    except Exception as exc:
        return jsonify(ok=False, error=f"Detection failed: {exc}"), 500

    image = "data:image/jpeg;base64," + base64.b64encode(payload_jpg).decode()

    return jsonify(
        ok=True,
        image=image,
        counts={n: counts.get(n, 0) for n in ZERO_COUNTS},
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=6070, threaded=True)
