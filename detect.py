import sys
import argparse
import colorsys
from collections import Counter
from pathlib import Path

import cv2
from ultralytics import YOLO
from ultralytics.utils.downloads import attempt_download_asset


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "yolo11n.pt"

CONF_THRESHOLD = 0.35
WINDOW_NAME = "Object Detection"

# At low resolution YOLO sometimes labels a bus as 'train', so ignore it.
IGNORE_CLASS_IDS = {6}

# All 80 COCO classes detected by YOLO11n
COCO_CLASS_NAMES = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    4: "airplane",
    5: "bus",
    6: "train",
    7: "truck",
    8: "boat",
    9: "traffic light",
    10: "fire hydrant",
    11: "stop sign",
    12: "parking meter",
    13: "bench",
    14: "bird",
    15: "cat",
    16: "dog",
    17: "horse",
    18: "sheep",
    19: "cow",
    20: "elephant",
    21: "bear",
    22: "zebra",
    23: "giraffe",
    24: "school bag",
    25: "umbrella",
    26: "handbag",
    27: "tie",
    28: "suitcase",
    29: "frisbee",
    30: "skis",
    31: "snowboard",
    32: "sports ball",
    33: "kite",
    34: "baseball bat",
    35: "baseball glove",
    36: "skateboard",
    37: "surfboard",
    38: "tennis racket",
    39: "bottle",
    40: "wine glass",
    41: "cup",
    42: "fork",
    43: "knife",
    44: "spoon",
    45: "bowl",
    46: "banana",
    47: "apple",
    48: "sandwich",
    49: "orange",
    50: "broccoli",
    51: "carrot",
    52: "hot dog",
    53: "pizza",
    54: "donut",
    55: "cake",
    56: "chair",
    57: "couch",
    58: "potted plant",
    59: "bed",
    60: "dining table",
    61: "toilet",
    62: "tv",
    63: "laptop",
    64: "mouse",
    65: "remote",
    66: "keyboard",
    67: "cell phone",
    68: "microwave",
    69: "oven",
    70: "toaster",
    71: "sink",
    72: "refrigerator",
    73: "book",
    74: "clock",
    75: "vase",
    76: "scissors",
    77: "teddy bear",
    78: "hair drier",
    79: "toothbrush",
}

COUNTER_ORDER = list(COCO_CLASS_NAMES.values())


def class_color(cls_id):
    """Stable, high-contrast BGR color for a class id."""
    hue = (cls_id * 0.618033988749895) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 0.95)
    return (int(b * 255), int(g * 255), int(r * 255))


def hex_color(bgr):
    b, g, r = bgr
    return f"#{r:02x}{g:02x}{b:02x}"


def parse_class_list(spec):
    """
    'all' / empty -> None (detect everything)
    otherwise comma separated class names or ids -> set of ids
    """
    if spec is None:
        return None

    spec = str(spec).strip()

    if spec == "" or spec.lower() in ("all", "*"):
        return None

    lookup = {name.lower(): cls_id for cls_id, name in COCO_CLASS_NAMES.items()}
    lookup["backpack"] = 24
    ids = set()

    for token in spec.split(","):
        token = token.strip().lower()

        if not token:
            continue

        if token.isdigit():
            ids.add(int(token))
        elif token in lookup:
            ids.add(lookup[token])
        else:
            raise ValueError(f"Unknown class: {token}")

    return ids


def load_model():
    """Load pretrained YOLO11n model."""
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    if not MODEL_PATH.exists():
        print(f"Downloading pretrained model to {MODEL_PATH}...")
        attempt_download_asset(str(MODEL_PATH))

    return YOLO(str(MODEL_PATH))


def draw_detections(frame, boxes, class_filter=None, names=None):
    """
    Draw bounding boxes and return object counts.

    class_filter: None = every class, otherwise a set of allowed class ids
    """
    if names is None:
        names = COCO_CLASS_NAMES

    counts = Counter()

    if boxes is None:
        return counts

    for box in boxes:
        cls_id = int(box.cls[0])

        if cls_id not in names:
            continue

        if cls_id in IGNORE_CLASS_IDS:
            continue

        if class_filter is not None and cls_id not in class_filter:
            continue

        label = names[cls_id]
        color = class_color(cls_id)
        confidence = float(box.conf[0])

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        # Bounding box
        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        # Label
        text = f"{label} {confidence:.0%}"

        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.55
        thickness = 2
        (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)

        ty = max(y1 - 10, th + 10)
        cv2.rectangle(
            frame,
            (x1, ty - th - 6),
            (x1 + tw + 8, ty + baseline - 4),
            color,
            -1
        )

        cv2.putText(
            frame,
            text,
            (x1 + 4, ty - 3),
            font,
            scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA
        )

        counts[label] += 1

    return counts


def draw_counts(frame, counts, max_rows=14):
    """Draw a panel with the classes detected in this frame."""

    shown = [
        (name, counts.get(name, 0))
        for name in COUNTER_ORDER
        if counts.get(name, 0) > 0
    ][:max_rows]

    panel_x = 10
    panel_y = 10
    panel_w = 230
    line_height = 26

    if not shown:
        shown = [("no objects", 0)]

    panel_h = 45 + line_height * len(shown)

    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (panel_x, panel_y),
        (panel_x + panel_w, panel_y + panel_h),
        (20, 20, 20),
        -1
    )

    cv2.addWeighted(
        overlay,
        0.65,
        frame,
        0.35,
        0,
        frame
    )

    cv2.putText(
        frame,
        "Object Count",
        (panel_x + 10, panel_y + 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    for i, (name, value) in enumerate(shown):

        y = panel_y + 60 + i * line_height

        cv2.putText(
            frame,
            f"{name}: {value}",
            (panel_x + 10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2
        )


def parse_source(source):
    """
    Convert numeric source like '0' to webcam index.
    Otherwise return the source as a video path.
    """

    if source.isdigit():
        return int(source)

    return source


def main():

    parser = argparse.ArgumentParser(
        description="YOLO11n Object Detection"
    )

    parser.add_argument(
        "--source",
        required=True,
        help="Webcam index or video file path"
    )

    parser.add_argument(
        "--classes",
        default="all",
        help="Comma separated class names or ids (e.g. person,car,dog) or 'all'"
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=CONF_THRESHOLD,
        help=f"Confidence threshold (default {CONF_THRESHOLD})"
    )

    args = parser.parse_args()

    try:
        class_filter = parse_class_list(args.classes)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    source = parse_source(args.source)

    # -----------------------------
    # Print source information
    # -----------------------------

    print(f"Source: {args.source}")
    print(f"Classes: {'all 80' if class_filter is None else len(class_filter)}")
    print(f"Confidence: {args.conf}")

    if isinstance(source, int):
        print("Source type: Webcam")
    else:
        print("Source type: Video File")

        if not Path(source).exists():
            print(f"Error: video file not found: {source}")
            return 1

    # -----------------------------
    # Load YOLO
    # -----------------------------

    model = load_model()

    # -----------------------------
    # Open source
    # -----------------------------

    cap = cv2.VideoCapture(source)

    if not cap.isOpened():

        print(
            f"Error: could not open source: {args.source}",
            file=sys.stderr
        )

        return 1

    # -----------------------------
    # Get video FPS
    # -----------------------------

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 30

    delay = max(1, int(1000 / fps))

    print(f"FPS: {fps:.2f}")
    print("Press Q to stop.")

    try:

        while True:

            ret, frame = cap.read()

            if not ret:

                if isinstance(source, int):

                    print(
                        "Error: failed to read webcam frame.",
                        file=sys.stderr
                    )

                else:

                    print("Video processing completed.")

                break

            # -----------------------------
            # YOLO Detection
            # -----------------------------

            results = model(
                frame,
                conf=args.conf,
                classes=None if class_filter is None else sorted(class_filter),
                verbose=False
            )

            # -----------------------------
            # Draw detections
            # -----------------------------

            counts = draw_detections(
                frame,
                results[0].boxes,
                class_filter=class_filter
            )

            # -----------------------------
            # Draw counter
            # -----------------------------

            draw_counts(
                frame,
                counts
            )

            # -----------------------------
            # Display
            # -----------------------------

            cv2.imshow(
                WINDOW_NAME,
                frame
            )

            # -----------------------------
            # Q = quit
            # -----------------------------

            if cv2.waitKey(delay) & 0xFF == ord("q"):
                break

    except KeyboardInterrupt:

        print("\nStopped by user.")

    finally:

        cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    sys.exit(main())