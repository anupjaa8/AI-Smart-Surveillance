import json
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from events import MonitoredZone, SurveillanceMonitor, format_video_timestamp, serialize_report_json
from vision import (
    CentroidTracker,
    OpenCVSingleTracker,
    OpticalFlowAnalyzer,
    TrackHistory,
    create_motion_subtractor,
    extract_ocr_details,
    find_tesseract_executable,
    get_available_opencv_trackers,
    prepare_frame,
    prepare_frame_stages,
    process_frame,
    render_hog_visualization,
)


class FakeTensor:
    def __init__(self, value):
        self.value = value

    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self.value)

    def item(self):
        return self.value


class FakeBox:
    def __init__(self, xyxy, cls_id=0, conf=0.9, track_id=None):
        self.xyxy = [FakeTensor(xyxy)]
        self.cls = [FakeTensor(cls_id)]
        self.conf = [FakeTensor(conf)]
        self.id = [FakeTensor(track_id)] if track_id is not None else None


class FakeModel:
    def __init__(self, boxes=None, names=None):
        self._boxes = boxes or [FakeBox([10, 20, 50, 80], cls_id=0, conf=0.9)]
        self._names = names or {0: "person", 2: "car"}

    def predict(self, frame, **kwargs):
        return [SimpleNamespace(names=self._names, boxes=self._boxes)]

    def track(self, frame, **kwargs):
        return [SimpleNamespace(names=self._names, boxes=self._boxes)]


class VisionTests(unittest.TestCase):
    def test_prepare_frame_resizes_and_returns_processing_features(self):
        frame = np.zeros((100, 200, 3), dtype=np.uint8)

        resized, enhanced, edges, threshold, hog_magnitude = prepare_frame(frame, 100)

        self.assertEqual(resized.shape, (50, 100, 3))
        self.assertEqual(enhanced.shape, (50, 100))
        self.assertEqual(edges.shape, (50, 100))
        self.assertEqual(threshold.shape, (50, 100))
        self.assertTrue(np.isfinite(hog_magnitude))

    def test_prepare_frame_stages_and_hog_visualization(self):
        frame = np.zeros((128, 160, 3), dtype=np.uint8)
        cv2.rectangle(frame, (30, 30), (110, 100), (255, 255, 255), 2)

        stages = prepare_frame_stages(frame, 160)
        hog_vis = render_hog_visualization(stages["enhanced"])

        self.assertEqual(stages["segmentation_overlay"].shape, frame.shape)
        self.assertGreater(stages["hog_dim"], 0)
        self.assertEqual(hog_vis.shape, frame.shape)
        self.assertGreater(int(hog_vis.sum()), 0)

    def test_prepare_frame_rejects_empty_input(self):
        with self.assertRaises(ValueError):
            prepare_frame(np.empty((0, 0, 3), dtype=np.uint8), 640)

    def test_process_frame_returns_detection_and_annotated_frame(self):
        frame = np.zeros((128, 128, 3), dtype=np.uint8)

        result = process_frame(frame, FakeModel(), confidence=0.25)

        self.assertEqual(result["detections"][0]["label"], "person")
        self.assertAlmostEqual(result["detections"][0]["confidence"], 0.9)
        self.assertEqual(result["annotated"].shape, frame.shape)
        self.assertEqual(result["face_count"], 0)
        self.assertEqual(result["motion_count"], 0)

    def test_process_frame_filters_target_classes(self):
        frame = np.zeros((128, 128, 3), dtype=np.uint8)
        model = FakeModel(
            boxes=[
                FakeBox([10, 10, 40, 40], cls_id=0, conf=0.8),
                FakeBox([50, 50, 100, 100], cls_id=2, conf=0.85),
            ]
        )

        result = process_frame(frame, model, confidence=0.25, target_classes={"car"})

        self.assertEqual(len(result["detections"]), 1)
        self.assertEqual(result["detections"][0]["label"], "car")

    def test_centroid_tracker_and_track_history_persist_ids_and_displacement(self):
        tracker = CentroidTracker()
        history = TrackHistory()
        frame = np.zeros((160, 160, 3), dtype=np.uint8)

        model_f1 = FakeModel(boxes=[FakeBox([20, 20, 50, 70], cls_id=0, conf=0.9)])
        model_f2 = FakeModel(boxes=[FakeBox([35, 20, 65, 70], cls_id=0, conf=0.9)])

        res1 = process_frame(
            frame,
            model_f1,
            confidence=0.25,
            tracking_mode="centroid",
            centroid_tracker=tracker,
            track_history=history,
        )
        res2 = process_frame(
            frame,
            model_f2,
            confidence=0.25,
            tracking_mode="centroid",
            centroid_tracker=tracker,
            track_history=history,
        )

        id1 = res1["detections"][0]["track_id"]
        id2 = res2["detections"][0]["track_id"]
        self.assertEqual(id1, id2)
        self.assertAlmostEqual(res2["detections"][0]["speed_px"], 15.0)
        summary = history.summary_rows()
        self.assertEqual(len(summary), 1)
        self.assertEqual(summary[0]["movement_status"], "Moving")

    def test_optical_flow_detects_moving_object(self):
        flow = OpticalFlowAnalyzer(motion_threshold=0.5)
        frame1 = np.zeros((120, 160), dtype=np.uint8)
        frame2 = np.zeros((120, 160), dtype=np.uint8)
        cv2.rectangle(frame1, (30, 40), (60, 70), 255, -1)
        cv2.rectangle(frame2, (42, 40), (72, 70), 255, -1)

        first = flow.analyze(frame1)
        second = flow.analyze(frame2)

        self.assertEqual(first["flow_mean"], 0.0)
        self.assertGreater(second["flow_max"], 1.0)
        self.assertEqual(second["flow_vis"].shape, (120, 160, 3))

    def test_mog2_motion_subtractor_detects_motion_region(self):
        subtractor = create_motion_subtractor()
        bg = np.zeros((160, 160, 3), dtype=np.uint8)
        for _ in range(5):
            subtractor.apply(bg)

        moving = bg.copy()
        cv2.rectangle(moving, (40, 40), (100, 100), (255, 255, 255), -1)
        result = process_frame(
            moving,
            FakeModel(boxes=[]),
            confidence=0.25,
            motion_subtractor=subtractor,
            min_motion_area=500,
        )
        self.assertGreaterEqual(result["motion_count"], 1)

    def test_opencv_tracker_if_available(self):
        available = get_available_opencv_trackers()
        if not available:
            self.skipTest("No OpenCV tracker available in this cv2 build.")
        tracker = OpenCVSingleTracker(available[0])
        f1 = np.zeros((160, 160, 3), dtype=np.uint8)
        cv2.rectangle(f1, (30, 30), (70, 70), (255, 255, 255), -1)
        f2 = np.zeros((160, 160, 3), dtype=np.uint8)
        cv2.rectangle(f2, (36, 30), (76, 70), (255, 255, 255), -1)

        out1 = tracker.update(f1, [{"label": "person", "confidence": 0.9, "x1": 30, "y1": 30, "x2": 70, "y2": 70}])
        out2 = tracker.update(f2, [])
        self.assertEqual(out1[0]["track_id"], 1)
        self.assertEqual(len(out2), 1)

    def test_extract_ocr_details_with_mocked_pytesseract(self):
        fake_pytesseract = SimpleNamespace(
            pytesseract=SimpleNamespace(tesseract_cmd="tesseract"),
            Output=SimpleNamespace(DICT="dict"),
            image_to_string=lambda img, config="": "GATE 04\n",
            image_to_data=lambda img, config="", output_type=None: {
                "text": ["GATE", "04"],
                "conf": ["95", "92"],
                "left": [10, 80],
                "top": [10, 10],
                "width": [50, 30],
                "height": [20, 20],
            },
        )
        gray = np.zeros((60, 120), dtype=np.uint8)
        with patch.dict(sys.modules, {"pytesseract": fake_pytesseract}):
            details = extract_ocr_details(gray)

        self.assertEqual(details["text"], "GATE 04")
        self.assertEqual(len(details["words"]), 2)
        self.assertIsNotNone(details["ocr_preview"])

    def test_find_tesseract_executable_checks_short_install_path(self):
        with (
            patch("vision.shutil.which", return_value=None),
            patch("vision.Path.is_file", side_effect=[True]),
        ):
            executable = find_tesseract_executable()

        self.assertEqual(executable, r"C:\Tesseract-OCR\tesseract.exe")


class EventsTests(unittest.TestCase):
    def test_surveillance_monitor_logs_roi_intrusion_snapshots_and_reports(self):
        zone = MonitoredZone(0.2, 0.2, 0.8, 0.8, label="Restricted Entry")
        monitor = SurveillanceMonitor(zone=zone, motion_region_threshold=1)
        frame = np.zeros((200, 200, 3), dtype=np.uint8)

        result = {
            "annotated": frame,
            "detections": [
                {"label": "person", "confidence": 0.92, "track_id": 1, "x1": 80, "y1": 80, "x2": 120, "y2": 140},
                {"label": "car", "confidence": 0.88, "track_id": 2, "x1": 10, "y1": 10, "x2": 30, "y2": 30},
            ],
            "face_count": 1,
            "motion_count": 2,
            "flow_mean": 1.6,
            "ocr_text": "EXIT A",
        }
        info = monitor.update(frame_index=25, result=result, fps=25.0)

        self.assertEqual(info["timestamp"], format_video_timestamp(25, 25.0))
        self.assertTrue(info["zone_intrusion"])
        event_types = {ev["event_type"] for ev in monitor.events}
        self.assertIn("Person in Monitored Zone", event_types)
        self.assertIn("Vehicle Detected", event_types)
        self.assertIn("Motion Alert", event_types)
        self.assertIn("OCR Text Extracted", event_types)
        self.assertGreaterEqual(len(monitor.snapshots), 1)

        det_df = monitor.detections_dataframe()
        self.assertEqual(len(det_df), 2)
        self.assertTrue(bool(det_df.iloc[0]["in_monitored_zone"]))

        report_json = json.loads(serialize_report_json(monitor.build_summary_report("cam1.mp4", "Recorded Video")))
        self.assertEqual(report_json["unique_tracked_objects"], 2)
        md = monitor.build_markdown_report("cam1.mp4", "Recorded Video")
        self.assertIn("Restricted Entry", md)
        self.assertIn("EXIT A", md)


if __name__ == "__main__":
    unittest.main()
