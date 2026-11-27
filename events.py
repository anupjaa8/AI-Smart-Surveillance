from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import json
from typing import Any

import cv2
import numpy as np
import pandas as pd

from vision import VEHICLE_CLASSES


@dataclass(frozen=True)
class MonitoredZone:
    """Normalized Region of Interest (ROI) coordinates in [0.0, 1.0]."""

    x1_pct: float = 0.2
    y1_pct: float = 0.2
    x2_pct: float = 0.8
    y2_pct: float = 0.85
    label: str = "Monitored Zone"

    def pixel_bounds(self, frame_shape: tuple[int, ...]) -> tuple[int, int, int, int]:
        height, width = frame_shape[:2]
        x1 = int(round(min(self.x1_pct, self.x2_pct) * width))
        y1 = int(round(min(self.y1_pct, self.y2_pct) * height))
        x2 = int(round(max(self.x1_pct, self.x2_pct) * width))
        y2 = int(round(max(self.y1_pct, self.y2_pct) * height))
        return x1, y1, x2, y2

    def contains_box(self, box: dict[str, Any], frame_shape: tuple[int, ...]) -> bool:
        """Return True when the detection's center lies inside the monitored zone."""
        zx1, zy1, zx2, zy2 = self.pixel_bounds(frame_shape)
        cx = (int(box["x1"]) + int(box["x2"])) / 2.0
        cy = (int(box["y1"]) + int(box["y2"])) / 2.0
        return zx1 <= cx <= zx2 and zy1 <= cy <= zy2

    def draw(self, frame: np.ndarray, intrusion: bool = False) -> None:
        zx1, zy1, zx2, zy2 = self.pixel_bounds(frame.shape)
        color = (40, 60, 255) if intrusion else (0, 200, 255)
        cv2.rectangle(frame, (zx1, zy1), (zx2, zy2), color, 2)
        tag = f"{self.label} [ALERT]" if intrusion else self.label
        cv2.putText(
            frame,
            tag,
            (zx1 + 6, max(20, zy1 + 22)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )


def format_video_timestamp(frame_index: int, fps: float) -> str:
    """Convert frame index and FPS to HH:MM:SS.mmm."""
    seconds = frame_index / max(fps, 1e-6)
    mins, sec = divmod(seconds, 60.0)
    hrs, mins = divmod(mins, 60.0)
    return f"{int(hrs):02d}:{int(mins):02d}:{sec:06.3f}"


@dataclass
class SurveillanceMonitor:
    """Aggregates detections, smart events, timestamps, snapshots, and reports."""

    zone: MonitoredZone | None = None
    motion_region_threshold: int = 1
    flow_alert_threshold: float = 1.2
    max_snapshots: int = 18
    snapshot_cooldown_frames: int = 20
    detections: list[dict[str, Any]] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    snapshots: list[dict[str, Any]] = field(default_factory=list)
    ocr_logs: list[dict[str, Any]] = field(default_factory=list)
    frame_timeline: list[dict[str, Any]] = field(default_factory=list)
    seen_tracks: set[tuple[str, int]] = field(default_factory=set)
    _last_snapshot_frame: dict[str, int] = field(default_factory=dict)
    _last_ocr_text: str = ""
    _last_event_frame: dict[str, int] = field(default_factory=dict)

    def _record_event(
        self,
        event_type: str,
        severity: str,
        message: str,
        frame_index: int,
        timestamp: str,
        annotated_frame: np.ndarray | None,
        cooldown_frames: int = 10,
    ) -> None:
        last_seen = self._last_event_frame.get(event_type, -10_000)
        if frame_index - last_seen < cooldown_frames:
            return
        self._last_event_frame[event_type] = frame_index
        self.events.append(
            {
                "frame": frame_index,
                "timestamp": timestamp,
                "event_type": event_type,
                "severity": severity,
                "message": message,
            }
        )
        last_snap = self._last_snapshot_frame.get(event_type, -10_000)
        if (
            annotated_frame is not None
            and len(self.snapshots) < self.max_snapshots
            and frame_index - last_snap >= self.snapshot_cooldown_frames
        ):
            self._last_snapshot_frame[event_type] = frame_index
            rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
            self.snapshots.append(
                {
                    "frame": frame_index,
                    "timestamp": timestamp,
                    "event_type": event_type,
                    "caption": f"[{timestamp}] {event_type}: {message}",
                    "image_rgb": rgb,
                }
            )

    def update(
        self,
        frame_index: int,
        result: dict[str, Any],
        fps: float = 25.0,
        wall_timestamp: str | None = None,
        annotate_zone: bool = True,
    ) -> dict[str, Any]:
        """Process one frame's vision output into detections, alerts, and snapshots."""
        timestamp = wall_timestamp or format_video_timestamp(frame_index, fps)
        annotated = result["annotated"]
        frame_shape = annotated.shape
        frame_detections = result.get("detections", [])

        zone_people = 0
        zone_vehicles = 0
        people_count = 0
        vehicle_count = 0

        for det in frame_detections:
            label = str(det["label"])
            in_zone = self.zone.contains_box(det, frame_shape) if self.zone is not None else False
            row = dict(det)
            row["frame"] = frame_index
            row["timestamp"] = timestamp
            row["in_monitored_zone"] = in_zone
            self.detections.append(row)

            track_id = row.get("track_id")
            if track_id is not None:
                self.seen_tracks.add((label, int(track_id)))

            if label == "person":
                people_count += 1
                if in_zone:
                    zone_people += 1
            elif label in VEHICLE_CLASSES:
                vehicle_count += 1
                if in_zone:
                    zone_vehicles += 1

        if self.zone is not None and annotate_zone:
            self.zone.draw(annotated, intrusion=(zone_people > 0 or zone_vehicles > 0))

        # Smart Event Detection rules
        if zone_people > 0:
            self._record_event(
                "Person in Monitored Zone",
                "HIGH",
                f"{zone_people} person(s) entered {self.zone.label if self.zone else 'monitored area'}.",
                frame_index,
                timestamp,
                annotated,
                cooldown_frames=12,
            )
        elif people_count > 0:
            self._record_event(
                "Person Detected",
                "INFO",
                f"Detected {people_count} person(s) in frame.",
                frame_index,
                timestamp,
                annotated,
                cooldown_frames=25,
            )

        if vehicle_count > 0:
            self._record_event(
                "Vehicle Detected",
                "INFO",
                f"Detected {vehicle_count} vehicle(s) ({zone_vehicles} in monitored zone).",
                frame_index,
                timestamp,
                annotated,
                cooldown_frames=20,
            )

        motion_count = int(result.get("motion_count", 0))
        flow_mean = float(result.get("flow_mean", 0.0))
        if motion_count >= self.motion_region_threshold or flow_mean >= self.flow_alert_threshold:
            self._record_event(
                "Motion Alert",
                "MEDIUM",
                f"Movement detected (regions={motion_count}, optical_flow={flow_mean:.2f}).",
                frame_index,
                timestamp,
                annotated,
                cooldown_frames=15,
            )

        face_count = int(result.get("face_count", 0))
        if face_count > 0:
            self._record_event(
                "Face Detected",
                "INFO",
                f"Haar Cascade detected {face_count} face(s).",
                frame_index,
                timestamp,
                annotated,
                cooldown_frames=25,
            )

        ocr_text = str(result.get("ocr_text", "")).strip()
        if ocr_text and ocr_text != self._last_ocr_text:
            self._last_ocr_text = ocr_text
            self.ocr_logs.append(
                {
                    "frame": frame_index,
                    "timestamp": timestamp,
                    "text": ocr_text,
                }
            )
            self._record_event(
                "OCR Text Extracted",
                "INFO",
                f"Extracted text: {ocr_text[:80]}",
                frame_index,
                timestamp,
                annotated,
                cooldown_frames=5,
            )

        self.frame_timeline.append(
            {
                "frame": frame_index,
                "timestamp": timestamp,
                "objects": len(frame_detections),
                "people": people_count,
                "vehicles": vehicle_count,
                "faces": face_count,
                "motion_regions": motion_count,
                "flow_mean": round(flow_mean, 3),
            }
        )
        return {
            "timestamp": timestamp,
            "people": people_count,
            "vehicles": vehicle_count,
            "zone_intrusion": zone_people > 0,
        }

    def detections_dataframe(self) -> pd.DataFrame:
        columns = [
            "frame",
            "timestamp",
            "label",
            "confidence",
            "track_id",
            "speed_px",
            "total_distance_px",
            "in_monitored_zone",
            "x1",
            "y1",
            "x2",
            "y2",
        ]
        if not self.detections:
            return pd.DataFrame(columns=columns)
        df = pd.DataFrame(self.detections)
        for col in columns:
            if col not in df.columns:
                df[col] = None
        return df[columns]

    def events_dataframe(self) -> pd.DataFrame:
        columns = ["frame", "timestamp", "event_type", "severity", "message"]
        if not self.events:
            return pd.DataFrame(columns=columns)
        return pd.DataFrame(self.events)[columns]

    def timeline_dataframe(self) -> pd.DataFrame:
        if not self.frame_timeline:
            return pd.DataFrame(
                columns=["frame", "timestamp", "objects", "people", "vehicles", "faces", "motion_regions", "flow_mean"]
            )
        return pd.DataFrame(self.frame_timeline)

    def build_summary_report(self, source_name: str, mode: str) -> dict[str, Any]:
        """Build a structured JSON-serializable summary report of the surveillance session."""
        class_counts: dict[str, int] = {}
        for det in self.detections:
            label = str(det["label"])
            class_counts[label] = class_counts.get(label, 0) + 1

        event_counts: dict[str, int] = {}
        for ev in self.events:
            ev_type = str(ev["event_type"])
            event_counts[ev_type] = event_counts.get(ev_type, 0) + 1

        return {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "source_name": source_name,
            "analysis_mode": mode,
            "frames_analyzed": len(self.frame_timeline),
            "total_detections": len(self.detections),
            "unique_tracked_objects": len(self.seen_tracks),
            "class_counts": dict(sorted(class_counts.items())),
            "total_faces_detected": sum(row["faces"] for row in self.frame_timeline),
            "total_motion_regions": sum(row["motion_regions"] for row in self.frame_timeline),
            "event_counts": dict(sorted(event_counts.items())),
            "ocr_findings_count": len(self.ocr_logs),
            "ocr_logs": self.ocr_logs,
            "recent_events": self.events[-25:],
        }

    def build_markdown_report(self, source_name: str, mode: str) -> str:
        """Format the surveillance summary as a downloadable Markdown report."""
        summary = self.build_summary_report(source_name, mode)
        lines = [
            "# AI-Powered Smart Surveillance Report",
            f"- **Generated At:** {summary['generated_at']}",
            f"- **Source:** {summary['source_name']}",
            f"- **Mode:** {summary['analysis_mode']}",
            f"- **Frames Analyzed:** {summary['frames_analyzed']}",
            f"- **Total Detections:** {summary['total_detections']}",
            f"- **Unique Tracked Objects:** {summary['unique_tracked_objects']}",
            f"- **Faces Detected (cumulative):** {summary['total_faces_detected']}",
            f"- **Motion Regions (cumulative):** {summary['total_motion_regions']}",
            "",
            "## Object Class Breakdown",
        ]
        if summary["class_counts"]:
            for label, count in summary["class_counts"].items():
                lines.append(f"- `{label}`: {count}")
        else:
            lines.append("- No objects detected.")

        lines.extend(["", "## Smart Event Log"])
        if self.events:
            for ev in self.events[:50]:
                lines.append(f"- `[{ev['timestamp']}]` **[{ev['severity']}] {ev['event_type']}**: {ev['message']}")
        else:
            lines.append("- No smart events triggered.")

        lines.extend(["", "## OCR Extracted Text"])
        if self.ocr_logs:
            for entry in self.ocr_logs:
                lines.append(f"- `[{entry['timestamp']}]` {entry['text']}")
        else:
            lines.append("- No text extracted.")

        return "\n".join(lines) + "\n"


def serialize_report_json(report: dict[str, Any]) -> bytes:
    return json.dumps(report, indent=2).encode("utf-8")
