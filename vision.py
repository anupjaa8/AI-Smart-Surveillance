from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import os
from pathlib import Path
import shutil
from typing import Any

import cv2
import numpy as np


SURVEILLANCE_CLASSES = frozenset({"person", "bicycle", "car", "motorcycle", "bus", "truck"})
VEHICLE_CLASSES = frozenset({"bicycle", "car", "motorcycle", "bus", "truck"})

_TRACK_PALETTE = (
    (60, 220, 100),
    (255, 190, 40),
    (80, 175, 255),
    (230, 100, 255),
    (50, 235, 235),
    (255, 110, 110),
)


def _track_color(track_id: int) -> tuple[int, int, int]:
    return _TRACK_PALETTE[abs(track_id) % len(_TRACK_PALETTE)]


def load_face_cascade() -> cv2.CascadeClassifier:
    """Load OpenCV's frontal-face Haar cascade classifier."""
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(cascade_path)
    if cascade.empty():
        raise RuntimeError(f"Could not load the Haar cascade at {cascade_path}")
    return cascade


def create_motion_subtractor() -> cv2.BackgroundSubtractor:
    """Create a MOG2 background subtractor for motion detection."""
    return cv2.createBackgroundSubtractorMOG2(
        history=500,
        varThreshold=32,
        detectShadows=False,
    )


def render_hog_visualization(enhanced_gray: np.ndarray, cell_size: int = 16) -> np.ndarray:
    """Render gradient orientation lines per spatial cell to visualize HOG features."""
    if enhanced_gray is None or enhanced_gray.size == 0:
        raise ValueError("Input grayscale image for HOG visualization is empty.")

    height, width = enhanced_gray.shape[:2]
    gx = cv2.Sobel(enhanced_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(enhanced_gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)

    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    max_mag = float(np.percentile(magnitude, 98)) if magnitude.size else 1.0
    max_mag = max(max_mag, 1e-5)

    half = cell_size * 0.42
    for cy in range(cell_size // 2, height, cell_size):
        for cx in range(cell_size // 2, width, cell_size):
            y0 = max(0, cy - cell_size // 2)
            y1 = min(height, cy + cell_size // 2)
            x0 = max(0, cx - cell_size // 2)
            x1 = min(width, cx + cell_size // 2)
            cell_mag = magnitude[y0:y1, x0:x1]
            cell_ang = angle[y0:y1, x0:x1]
            if cell_mag.size == 0:
                continue

            hist, _ = np.histogram(
                cell_ang % 180.0,
                bins=9,
                range=(0.0, 180.0),
                weights=cell_mag,
            )
            dominant_bin = int(np.argmax(hist))
            strength = min(1.0, float(np.mean(cell_mag)) / max_mag)
            if strength < 0.08:
                continue

            theta = np.deg2rad(dominant_bin * 20.0 + 10.0 + 90.0)
            dx = int(round(np.cos(theta) * half * strength))
            dy = int(round(np.sin(theta) * half * strength))
            intensity = int(80 + 175 * strength)
            cv2.line(
                canvas,
                (cx - dx, cy - dy),
                (cx + dx, cy + dy),
                (40, intensity, 255),
                1,
                cv2.LINE_AA,
            )
    return canvas


def detect_hog_people(frame: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Run OpenCV's built-in HOG + linear SVM pedestrian detector."""
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    if frame.shape[0] < 128 or frame.shape[1] < 64:
        return []
    rects, _ = hog.detectMultiScale(
        frame,
        winStride=(8, 8),
        padding=(8, 8),
        scale=1.05,
    )
    return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in rects]


def prepare_frame_stages(frame: np.ndarray, max_width: int) -> dict[str, Any]:
    """Resize frame and compute grayscale, CLAHE enhancement, segmentation, and HOG features."""
    if frame is None or frame.size == 0:
        raise ValueError("The input frame is empty.")

    height, width = frame.shape[:2]
    if width > max_width:
        scale = max_width / width
        frame = cv2.resize(
            frame,
            (max_width, max(1, int(height * scale))),
            interpolation=cv2.INTER_AREA,
        )

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)
    edges = cv2.Canny(blurred, 60, 150)
    _, threshold = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )
    adaptive_threshold = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        15,
        4,
    )

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    segmentation_overlay = frame.copy()
    cv2.drawContours(segmentation_overlay, contours, -1, (0, 220, 255), 1)

    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    hog_input = cv2.resize(enhanced, (64, 128), interpolation=cv2.INTER_AREA)
    hog_features = hog.compute(hog_input)
    hog_magnitude = float(np.linalg.norm(hog_features)) if hog_features is not None else 0.0
    hog_dim = int(hog_features.size) if hog_features is not None else 0

    return {
        "frame": frame,
        "gray": gray,
        "enhanced": enhanced,
        "edges": edges,
        "threshold": threshold,
        "adaptive_threshold": adaptive_threshold,
        "segmentation_overlay": segmentation_overlay,
        "hog_magnitude": hog_magnitude,
        "hog_dim": hog_dim,
    }


def prepare_frame(frame: np.ndarray, max_width: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Return core preprocessed images and HOG feature magnitude (backwards-compatible tuple)."""
    stages = prepare_frame_stages(frame, max_width)
    return (
        stages["frame"],
        stages["enhanced"],
        stages["edges"],
        stages["threshold"],
        stages["hog_magnitude"],
    )


class OpticalFlowAnalyzer:
    """Compute dense Farneback optical flow across consecutive frames."""

    def __init__(self, motion_threshold: float = 1.5) -> None:
        self.prev_gray: np.ndarray | None = None
        self.motion_threshold = motion_threshold

    def reset(self) -> None:
        self.prev_gray = None

    def analyze(self, gray: np.ndarray) -> dict[str, Any]:
        """Return optical flow HSV visualization, magnitude stats, and active ratio."""
        if gray is None or gray.size == 0:
            raise ValueError("Grayscale frame for optical flow cannot be empty.")

        if self.prev_gray is None or self.prev_gray.shape != gray.shape:
            self.prev_gray = gray.copy()
            blank = np.zeros((*gray.shape[:2], 3), dtype=np.uint8)
            return {
                "flow_vis": blank,
                "flow_mean": 0.0,
                "flow_max": 0.0,
                "flow_active_ratio": 0.0,
                "flow_mask": np.zeros(gray.shape[:2], dtype=np.uint8),
            }

        flow = cv2.calcOpticalFlowFarneback(
            self.prev_gray,
            gray,
            None,
            pyr_scale=0.5,
            levels=3,
            winsize=15,
            iterations=3,
            poly_n=5,
            poly_sigma=1.2,
            flags=0,
        )
        self.prev_gray = gray.copy()

        magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1], angleInDegrees=True)
        hsv = np.zeros((*gray.shape[:2], 3), dtype=np.uint8)
        hsv[..., 0] = (angle / 2.0).astype(np.uint8)
        hsv[..., 1] = 255
        scaled_mag = np.clip(magnitude * 25.0, 0, 255).astype(np.uint8)
        hsv[..., 2] = scaled_mag
        flow_vis = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

        flow_mask = (magnitude >= self.motion_threshold).astype(np.uint8) * 255
        return {
            "flow_vis": flow_vis,
            "flow_mean": float(np.mean(magnitude)),
            "flow_max": float(np.max(magnitude)),
            "flow_active_ratio": float(np.mean(magnitude >= self.motion_threshold)),
            "flow_mask": flow_mask,
        }


def get_available_opencv_trackers() -> list[str]:
    """Return available OpenCV single-object tracker names on this installation."""
    candidates = ("CSRT", "KCF", "MIL")
    available: list[str] = []
    for name in candidates:
        if _find_tracker_factory(name) is not None:
            available.append(name)
    return available


def _find_tracker_factory(name: str):
    attr = f"Tracker{name.upper()}_create"
    factory = getattr(cv2, attr, None)
    if factory is not None:
        return factory
    legacy = getattr(cv2, "legacy", None)
    if legacy is not None:
        return getattr(legacy, attr, None)
    return None


def create_opencv_tracker(name: str):
    """Instantiate an OpenCV tracker by algorithm name (CSRT, KCF, or MIL)."""
    factory = _find_tracker_factory(name)
    if factory is None:
        raise RuntimeError(f"OpenCV tracker '{name}' is not available in this cv2 build.")
    return factory()


class OpenCVSingleTracker:
    """Tracks a primary detected object using OpenCV CSRT/KCF/MIL across video frames."""

    def __init__(self, algorithm: str = "MIL") -> None:
        self.algorithm = algorithm
        self.tracker = None
        self.label: str = "target"
        self.track_id: int = 1
        self.active: bool = False

    def reset(self) -> None:
        self.tracker = None
        self.active = False

    def update(
        self,
        frame: np.ndarray,
        detections: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Update OpenCV tracker or initialize it from the highest-confidence detection."""
        if not self.active and detections:
            best = max(detections, key=lambda d: float(d.get("confidence", 0.0)))
            x1, y1, x2, y2 = int(best["x1"]), int(best["y1"]), int(best["x2"]), int(best["y2"])
            w, h = max(1, x2 - x1), max(1, y2 - y1)
            tracker = create_opencv_tracker(self.algorithm)
            tracker.init(frame, (x1, y1, w, h))
            self.tracker = tracker
            self.label = str(best.get("label", "object"))
            self.active = True
            updated = dict(best)
            updated["track_id"] = self.track_id
            return [updated]

        if self.active and self.tracker is not None:
            ok, bbox = self.tracker.update(frame)
            if ok:
                x, y, w, h = [int(round(v)) for v in bbox]
                return [
                    {
                        "label": self.label,
                        "confidence": 1.0,
                        "track_id": self.track_id,
                        "x1": max(0, x),
                        "y1": max(0, y),
                        "x2": max(0, x + w),
                        "y2": max(0, y + h),
                    }
                ]
            self.active = False
            self.tracker = None
            self.track_id += 1

        return detections


@dataclass
class _TrackedObjectState:
    track_id: int
    label: str
    bbox: tuple[int, int, int, int]
    centroid: tuple[float, float]
    disappeared: int = 0


class CentroidTracker:
    """Lightweight IoU + Euclidean centroid tracker for multi-object tracking."""

    def __init__(self, max_disappeared: int = 12, max_distance: float = 120.0) -> None:
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        self.next_id = 1
        self.objects: dict[int, _TrackedObjectState] = {}

    def reset(self) -> None:
        self.next_id = 1
        self.objects.clear()

    @staticmethod
    def _centroid(box: tuple[int, int, int, int]) -> tuple[float, float]:
        x1, y1, x2, y2 = box
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @staticmethod
    def _iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b
        ix1 = max(ax1, bx1)
        iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2)
        iy2 = min(ay2, by2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        if inter == 0:
            return 0.0
        area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
        area_b = max(1, (bx2 - bx1) * (by2 - by1))
        return inter / float(area_a + area_b - inter)

    def update(self, detections: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Assign persistent track_id values to current-frame detections."""
        if not detections:
            to_remove = []
            for tid, state in self.objects.items():
                state.disappeared += 1
                if state.disappeared > self.max_disappeared:
                    to_remove.append(tid)
            for tid in to_remove:
                del self.objects[tid]
            return []

        boxes = [
            (int(d["x1"]), int(d["y1"]), int(d["x2"]), int(d["y2"]))
            for d in detections
        ]
        centroids = [self._centroid(box) for box in boxes]

        if not self.objects:
            results = []
            for det, box, centroid in zip(detections, boxes, centroids):
                tid = self.next_id
                self.next_id += 1
                self.objects[tid] = _TrackedObjectState(
                    track_id=tid,
                    label=str(det["label"]),
                    bbox=box,
                    centroid=centroid,
                )
                updated = dict(det)
                updated["track_id"] = tid
                results.append(updated)
            return results

        existing_ids = list(self.objects.keys())
        used_existing: set[int] = set()
        used_detections: set[int] = set()
        assigned: dict[int, int] = {}

        pairs: list[tuple[float, int, int]] = []
        for det_idx, (det, box, centroid) in enumerate(zip(detections, boxes, centroids)):
            for tid in existing_ids:
                state = self.objects[tid]
                if state.label != str(det["label"]):
                    continue
                dist = float(np.hypot(centroid[0] - state.centroid[0], centroid[1] - state.centroid[1]))
                iou = self._iou(box, state.bbox)
                if dist <= self.max_distance or iou > 0.15:
                    score = dist - (iou * 80.0)
                    pairs.append((score, tid, det_idx))

        pairs.sort(key=lambda item: item[0])
        for _, tid, det_idx in pairs:
            if tid in used_existing or det_idx in used_detections:
                continue
            used_existing.add(tid)
            used_detections.add(det_idx)
            assigned[det_idx] = tid
            self.objects[tid].bbox = boxes[det_idx]
            self.objects[tid].centroid = centroids[det_idx]
            self.objects[tid].disappeared = 0

        for tid in existing_ids:
            if tid not in used_existing:
                self.objects[tid].disappeared += 1
                if self.objects[tid].disappeared > self.max_disappeared:
                    del self.objects[tid]

        results = []
        for det_idx, det in enumerate(detections):
            updated = dict(det)
            if det_idx in assigned:
                updated["track_id"] = assigned[det_idx]
            else:
                tid = self.next_id
                self.next_id += 1
                self.objects[tid] = _TrackedObjectState(
                    track_id=tid,
                    label=str(det["label"]),
                    bbox=boxes[det_idx],
                    centroid=centroids[det_idx],
                )
                updated["track_id"] = tid
            results.append(updated)
        return results


@dataclass
class TrackHistory:
    """Stores per-ID centroid trails and movement metrics across frames."""

    max_points: int = 32
    trails: dict[int, deque[tuple[int, int]]] = field(default_factory=dict)
    labels: dict[int, str] = field(default_factory=dict)
    total_distance: dict[int, float] = field(default_factory=dict)
    last_speed: dict[int, float] = field(default_factory=dict)

    def reset(self) -> None:
        self.trails.clear()
        self.labels.clear()
        self.total_distance.clear()
        self.last_speed.clear()

    def update(self, detections: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Update trails and annotate detections with speed_px and total_distance_px."""
        enriched: list[dict[str, Any]] = []
        for det in detections:
            row = dict(det)
            track_id = row.get("track_id")
            if track_id is not None:
                tid = int(track_id)
                cx = int((int(row["x1"]) + int(row["x2"])) / 2)
                cy = int((int(row["y1"]) + int(row["y2"])) / 2)
                trail = self.trails.setdefault(tid, deque(maxlen=self.max_points))
                step = 0.0
                if trail:
                    px, py = trail[-1]
                    step = float(np.hypot(cx - px, cy - py))
                trail.append((cx, cy))
                self.labels[tid] = str(row.get("label", "object"))
                self.total_distance[tid] = self.total_distance.get(tid, 0.0) + step
                self.last_speed[tid] = step
                row["speed_px"] = round(step, 2)
                row["total_distance_px"] = round(self.total_distance[tid], 2)
            else:
                row["speed_px"] = 0.0
                row["total_distance_px"] = 0.0
            enriched.append(row)
        return enriched

    def draw(self, frame: np.ndarray, active_ids: set[int] | None = None) -> None:
        """Draw trajectory polylines for tracked objects onto the frame."""
        for tid, points in self.trails.items():
            if active_ids is not None and tid not in active_ids:
                continue
            if len(points) < 2:
                continue
            pts = np.asarray(points, dtype=np.int32).reshape((-1, 1, 2))
            color = _track_color(tid)
            cv2.polylines(frame, [pts], isClosed=False, color=color, thickness=2, lineType=cv2.LINE_AA)
            cv2.circle(frame, points[-1], 4, color, -1)

    def summary_rows(self) -> list[dict[str, Any]]:
        """Return per-track movement summary rows."""
        rows = []
        for tid in sorted(self.trails):
            dist = self.total_distance.get(tid, 0.0)
            speed = self.last_speed.get(tid, 0.0)
            rows.append(
                {
                    "track_id": tid,
                    "label": self.labels.get(tid, "object"),
                    "frames_seen": len(self.trails[tid]),
                    "last_speed_px": round(speed, 2),
                    "total_distance_px": round(dist, 2),
                    "movement_status": "Moving" if dist >= 15.0 or speed >= 2.0 else "Stationary",
                }
            )
        return rows


def find_tesseract_executable() -> str | None:
    """Locate the Tesseract OCR executable on PATH or standard Windows install paths."""
    found = shutil.which("tesseract")
    if found:
        return found
    for candidate in (
        r"C:\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"),
    ):
        if Path(candidate).is_file():
            return candidate
    return None


def check_tesseract_status() -> tuple[bool, str]:
    """Check whether pytesseract and the Tesseract binary are both ready."""
    try:
        import pytesseract
    except ImportError:
        return False, "Python package 'pytesseract' is not installed."

    exe = find_tesseract_executable()
    if exe:
        pytesseract.pytesseract.tesseract_cmd = exe
    try:
        version = pytesseract.get_tesseract_version()
        return True, f"Tesseract {version} ready"
    except Exception as exc:  # noqa: BLE001 - pytesseract raises TesseractNotFoundError/OSError
        return False, f"Tesseract OCR executable not found: {exc}"


def extract_ocr_details(enhanced_gray: np.ndarray) -> dict[str, Any]:
    """Run Tesseract OCR and return extracted text, word boxes, and an annotated preview."""
    import pytesseract

    exe = find_tesseract_executable()
    if exe:
        pytesseract.pytesseract.tesseract_cmd = exe

    prepared = cv2.resize(enhanced_gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    text = pytesseract.image_to_string(prepared, config="--psm 6").strip()
    preview = cv2.cvtColor(prepared, cv2.COLOR_GRAY2BGR)
    words: list[dict[str, Any]] = []

    try:
        data = pytesseract.image_to_data(
            prepared,
            config="--psm 6",
            output_type=pytesseract.Output.DICT,
        )
        n_items = len(data.get("text", []))
        for idx in range(n_items):
            word = str(data["text"][idx]).strip()
            conf_raw = str(data["conf"][idx])
            try:
                conf = float(conf_raw)
            except ValueError:
                conf = -1.0
            if not word or conf < 30.0:
                continue
            x = int(data["left"][idx])
            y = int(data["top"][idx])
            w = int(data["width"][idx])
            h = int(data["height"][idx])
            cv2.rectangle(preview, (x, y), (x + w, y + h), (40, 210, 255), 2)
            cv2.putText(
                preview,
                word,
                (x, max(16, y - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (40, 210, 255),
                1,
                cv2.LINE_AA,
            )
            words.append({"text": word, "confidence": round(conf, 1), "x": x // 2, "y": y // 2})
    except Exception:  # noqa: BLE001 - image_to_data is best-effort enrichment
        pass

    return {
        "text": text,
        "words": words,
        "ocr_preview": preview,
    }


def _read_ocr_text(enhanced: np.ndarray) -> str:
    return str(extract_ocr_details(enhanced)["text"])


def process_frame(
    frame: np.ndarray,
    model: Any,
    confidence: float,
    cascade: cv2.CascadeClassifier | None = None,
    motion_subtractor: cv2.BackgroundSubtractor | None = None,
    enable_ocr: bool = False,
    max_width: int = 1280,
    tracking: bool = False,
    tracking_mode: str | None = None,
    centroid_tracker: CentroidTracker | None = None,
    opencv_tracker: OpenCVSingleTracker | None = None,
    track_history: TrackHistory | None = None,
    optical_flow: OpticalFlowAnalyzer | None = None,
    target_classes: set[str] | frozenset[str] | None = None,
    min_motion_area: int = 700,
    draw_trajectories: bool = True,
    include_visuals: bool = True,
) -> dict[str, Any]:
    """Run integrated CV pipeline on one frame and return annotated output and module metrics."""
    stages = prepare_frame_stages(frame, max_width)
    processed = stages["frame"]
    enhanced = stages["enhanced"]
    gray = stages["gray"]
    analysis_frame = processed.copy()

    effective_mode = tracking_mode or ("yolo" if tracking else "off")
    inference = (
        model.track(analysis_frame, persist=True, conf=confidence, verbose=False)
        if effective_mode == "yolo"
        else model.predict(analysis_frame, conf=confidence, verbose=False)
    )

    detections: list[dict[str, Any]] = []
    result = inference[0]
    names = result.names
    if result.boxes is not None:
        for box in result.boxes:
            coordinates = box.xyxy[0].cpu().numpy().astype(int).tolist()
            class_id = int(box.cls[0].item())
            score = float(box.conf[0].item())
            track_id = int(box.id[0].item()) if box.id is not None else None
            label = str(names[class_id])
            if target_classes and label not in target_classes:
                continue
            x1, y1, x2, y2 = coordinates
            detections.append(
                {
                    "label": label,
                    "confidence": round(score, 4),
                    "track_id": track_id,
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                }
            )

    if effective_mode == "centroid" and centroid_tracker is not None:
        detections = centroid_tracker.update(detections)
    elif effective_mode == "opencv" and opencv_tracker is not None:
        detections = opencv_tracker.update(analysis_frame, detections)

    if track_history is not None and effective_mode != "off":
        detections = track_history.update(detections)

    active_ids: set[int] = set()
    for det in detections:
        x1, y1, x2, y2 = int(det["x1"]), int(det["y1"]), int(det["x2"]), int(det["y2"])
        label = str(det["label"])
        score = float(det["confidence"])
        track_id = det.get("track_id")
        if track_id is not None:
            active_ids.add(int(track_id))
            color = _track_color(int(track_id))
            display_label = f"#{track_id} {label} {score:.2f}"
        else:
            color = (60, 220, 100)
            display_label = f"{label} {score:.2f}"

        cv2.rectangle(processed, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            processed,
            display_label,
            (x1, max(18, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

    if draw_trajectories and track_history is not None and effective_mode != "off":
        track_history.draw(processed, active_ids=active_ids or None)

    faces_boxes: list[tuple[int, int, int, int]] = []
    face_crops: list[np.ndarray] = []
    if cascade is not None:
        detected = cascade.detectMultiScale(
            enhanced,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(24, 24),
        )
        for x, y, width, height in detected:
            box = (int(x), int(y), int(width), int(height))
            faces_boxes.append(box)
            cv2.rectangle(processed, (box[0], box[1]), (box[0] + box[2], box[1] + box[3]), (255, 170, 35), 2)
            cv2.putText(
                processed,
                "Face",
                (box[0], max(18, box[1] - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 170, 35),
                2,
                cv2.LINE_AA,
            )
            if include_visuals:
                crop = analysis_frame[box[1] : box[1] + box[3], box[0] : box[0] + box[2]]
                if crop.size > 0:
                    face_crops.append(crop)

    motion_count = 0
    motion_area = 0
    motion_mask: np.ndarray | None = None
    if motion_subtractor is not None:
        mask = motion_subtractor.apply(analysis_frame)
        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_OPEN,
            np.ones((3, 3), dtype=np.uint8),
        )
        motion_mask = mask
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_motion_area:
                continue
            x, y, width, height = cv2.boundingRect(contour)
            cv2.rectangle(processed, (x, y), (x + width, y + height), (30, 190, 255), 1)
            motion_count += 1
            motion_area += int(area)

    flow_result: dict[str, Any] = {
        "flow_vis": None,
        "flow_mean": 0.0,
        "flow_max": 0.0,
        "flow_active_ratio": 0.0,
    }
    if optical_flow is not None:
        flow_result = optical_flow.analyze(gray)

    ocr_details = (
        extract_ocr_details(enhanced)
        if enable_ocr
        else {"text": "", "words": [], "ocr_preview": None}
    )

    hog_vis = render_hog_visualization(enhanced) if include_visuals else None

    return {
        "annotated": processed,
        "original": analysis_frame,
        "gray": gray,
        "enhanced": enhanced,
        "edges": stages["edges"],
        "threshold": stages["threshold"],
        "adaptive_threshold": stages["adaptive_threshold"],
        "segmentation_overlay": stages["segmentation_overlay"],
        "hog_magnitude": stages["hog_magnitude"],
        "hog_dim": stages["hog_dim"],
        "hog_vis": hog_vis,
        "detections": detections,
        "face_count": len(faces_boxes),
        "face_boxes": faces_boxes,
        "face_crops": face_crops,
        "motion_count": motion_count,
        "motion_area": motion_area,
        "motion_mask": motion_mask,
        "flow_vis": flow_result["flow_vis"],
        "flow_mean": flow_result["flow_mean"],
        "flow_max": flow_result["flow_max"],
        "flow_active_ratio": flow_result["flow_active_ratio"],
        "ocr_text": ocr_details["text"],
        "ocr_words": ocr_details["words"],
        "ocr_preview": ocr_details["ocr_preview"],
    }
