from __future__ import annotations

from datetime import datetime
import io
import tempfile
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

from events import (
    MonitoredZone,
    SurveillanceMonitor,
    serialize_report_json,
)
from vision import (
    SURVEILLANCE_CLASSES,
    VEHICLE_CLASSES,
    CentroidTracker,
    OpenCVSingleTracker,
    OpticalFlowAnalyzer,
    TrackHistory,
    check_tesseract_status,
    create_motion_subtractor,
    detect_hog_people,
    get_available_opencv_trackers,
    load_face_cascade,
    process_frame,
)


st.set_page_config(
    page_title="AI-Powered Smart Surveillance",
    page_icon="📹",
    layout="wide",
)


@st.cache_resource
def load_model(weights: str) -> YOLO:
    return YOLO(weights)


def image_to_bgr(image: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)


def _tracking_key(label: str) -> str:
    mapping = {
        "YOLO Tracker": "yolo",
        "Centroid / IoU Tracker": "centroid",
        "Off": "off",
    }
    if label in mapping:
        return mapping[label]
    if label.startswith("OpenCV "):
        return "opencv"
    return "off"


def _opencv_algo_from_label(label: str) -> str:
    return label.replace("OpenCV ", "").strip() or "MIL"


def _build_session_components(settings: dict[str, Any]) -> dict[str, Any]:
    cascade = load_face_cascade() if settings["faces"] else None
    motion_mode = settings["motion_mode"]
    motion_subtractor = (
        create_motion_subtractor()
        if motion_mode in ("MOG2 + Optical Flow", "MOG2 Background Subtraction")
        else None
    )
    optical_flow = (
        OpticalFlowAnalyzer()
        if motion_mode in ("MOG2 + Optical Flow", "Optical Flow (Farneback)")
        else None
    )
    track_mode = _tracking_key(settings["tracking_label"])
    centroid_tracker = CentroidTracker() if track_mode == "centroid" else None
    opencv_tracker = (
        OpenCVSingleTracker(_opencv_algo_from_label(settings["tracking_label"]))
        if track_mode == "opencv"
        else None
    )
    track_history = TrackHistory() if track_mode != "off" else None
    zone = settings["zone"]
    monitor = SurveillanceMonitor(
        zone=zone,
        motion_region_threshold=settings["motion_alert_regions"],
        flow_alert_threshold=settings["flow_alert_threshold"],
    )
    return {
        "cascade": cascade,
        "motion_subtractor": motion_subtractor,
        "optical_flow": optical_flow,
        "track_mode": track_mode,
        "centroid_tracker": centroid_tracker,
        "opencv_tracker": opencv_tracker,
        "track_history": track_history,
        "monitor": monitor,
    }


def _plot_class_counts(detections_df: pd.DataFrame) -> plt.Figure | None:
    if detections_df.empty:
        return None
    counts = detections_df["label"].value_counts().head(10)
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    counts.sort_values().plot(kind="barh", ax=ax, color="#2E86AB")
    ax.set_title("Detected Object Classes")
    ax.set_xlabel("Detection Count")
    ax.set_ylabel("")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    return fig


def _plot_confidence_hist(detections_df: pd.DataFrame) -> plt.Figure | None:
    if detections_df.empty:
        return None
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.hist(detections_df["confidence"].astype(float), bins=12, range=(0.0, 1.0), color="#3AAFA9", edgecolor="white")
    ax.set_title("Detection Confidence Distribution")
    ax.set_xlabel("Confidence Score")
    ax.set_ylabel("Frequency")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


def _plot_timeline(timeline_df: pd.DataFrame) -> plt.Figure | None:
    if len(timeline_df) < 2:
        return None
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    ax.plot(timeline_df["frame"], timeline_df["objects"], label="Objects", color="#2E86AB", linewidth=2)
    ax.plot(timeline_df["frame"], timeline_df["people"], label="People", color="#28A745", linewidth=1.6)
    ax.plot(timeline_df["frame"], timeline_df["vehicles"], label="Vehicles", color="#F39C12", linewidth=1.6)
    ax.plot(timeline_df["frame"], timeline_df["motion_regions"], label="Motion regions", color="#E74C3C", linestyle="--")
    ax.set_title("Activity Over Frames")
    ax.set_xlabel("Frame")
    ax.set_ylabel("Count")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def analyze_image(uploaded_bytes: bytes, source_name: str, settings: dict[str, Any]) -> dict[str, Any]:
    image = Image.open(io.BytesIO(uploaded_bytes))
    frame = image_to_bgr(image)
    model = load_model(settings["weights"])
    components = _build_session_components(settings)

    result = process_frame(
        frame,
        model=model,
        confidence=settings["confidence"],
        cascade=components["cascade"],
        motion_subtractor=components["motion_subtractor"],
        enable_ocr=settings["ocr"],
        max_width=settings["max_width"],
        tracking_mode="off",
        optical_flow=components["optical_flow"],
        target_classes=settings["target_classes"],
        min_motion_area=settings["min_motion_area"],
        draw_trajectories=False,
        include_visuals=True,
    )
    hog_people = detect_hog_people(result["original"])
    monitor: SurveillanceMonitor = components["monitor"]
    monitor.update(
        frame_index=0,
        result=result,
        fps=1.0,
        wall_timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    )

    return {
        "mode": "Image",
        "source_name": source_name,
        "frames_analyzed": 1,
        "video_bytes": None,
        "last_result": result,
        "hog_people_count": len(hog_people),
        "monitor": monitor,
        "track_summary": [],
        "truncated_warning": None,
    }


def analyze_video(
    video_bytes: bytes,
    source_name: str,
    settings: dict[str, Any],
) -> dict[str, Any]:
    model = load_model(settings["weights"])
    components = _build_session_components(settings)
    monitor: SurveillanceMonitor = components["monitor"]
    track_history: TrackHistory | None = components["track_history"]

    with tempfile.TemporaryDirectory(prefix="smart-surveillance-") as work_dir:
        suffix = Path(source_name).suffix.lower() or ".mp4"
        input_path = Path(work_dir) / f"uploaded-video{suffix}"
        output_path = Path(work_dir) / "processed.mp4"
        input_path.write_bytes(video_bytes)

        capture = cv2.VideoCapture(str(input_path))
        if not capture.isOpened():
            raise RuntimeError("OpenCV could not open this video. Try an MP4, AVI, MOV, or MKV file.")

        fps = capture.get(cv2.CAP_PROP_FPS)
        fps = fps if np.isfinite(fps) and fps > 0 else 25.0
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        scale = min(1.0, settings["max_width"] / max(width, 1))
        output_size = (max(1, int(width * scale)), max(1, int(height * scale)))

        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            max(1.0, fps / max(1, settings["frame_stride"])),
            output_size,
        )
        if not writer.isOpened():
            capture.release()
            raise RuntimeError("OpenCV could not initialize an MP4 writer on this system.")

        progress = st.progress(0, text="Analyzing video frames...")
        preview = st.empty()
        max_frames = settings["max_frames"]
        frame_stride = settings["frame_stride"]

        raw_index = 0
        analyzed_count = 0
        last_result: dict[str, Any] | None = None

        try:
            while analyzed_count < max_frames:
                ok, frame = capture.read()
                if not ok:
                    break
                if raw_index % frame_stride != 0:
                    raw_index += 1
                    continue

                is_key_visual = analyzed_count == 0 or analyzed_count % 10 == 0
                result = process_frame(
                    frame,
                    model=model,
                    confidence=settings["confidence"],
                    cascade=components["cascade"],
                    motion_subtractor=components["motion_subtractor"],
                    enable_ocr=settings["ocr"] and (analyzed_count % 15 == 0),
                    max_width=settings["max_width"],
                    tracking_mode=components["track_mode"],
                    centroid_tracker=components["centroid_tracker"],
                    opencv_tracker=components["opencv_tracker"],
                    track_history=track_history,
                    optical_flow=components["optical_flow"],
                    target_classes=settings["target_classes"],
                    min_motion_area=settings["min_motion_area"],
                    draw_trajectories=settings["draw_trajectories"],
                    include_visuals=is_key_visual,
                )
                monitor.update(frame_index=raw_index, result=result, fps=fps)
                writer.write(result["annotated"])
                last_result = result

                if analyzed_count % 10 == 0:
                    preview.image(
                        cv2.cvtColor(result["annotated"], cv2.COLOR_BGR2RGB),
                        caption=f"Processing frame {raw_index + 1}",
                        use_container_width=True,
                    )
                    denom = min(total_frames // max(1, frame_stride), max_frames) if total_frames > 0 else max_frames
                    progress.progress(
                        min(1.0, (analyzed_count + 1) / max(denom, 1)),
                        text=f"Analyzed {analyzed_count + 1} frames",
                    )

                analyzed_count += 1
                raw_index += 1
        finally:
            capture.release()
            writer.release()

        if analyzed_count == 0 or last_result is None:
            raise RuntimeError("No readable frames were found in the uploaded video.")

        progress.progress(1.0, text=f"Finished analyzing {analyzed_count} frames")
        preview.empty()

        # Ensure visualization fields exist on last_result for the inspection tabs
        if last_result.get("hog_vis") is None:
            from vision import render_hog_visualization

            last_result["hog_vis"] = render_hog_visualization(last_result["enhanced"])

        truncated_warning = None
        if total_frames > max_frames * frame_stride:
            truncated_warning = (
                f"Stopped at the configured limit of {max_frames} analyzed frames "
                f"(video contains about {total_frames} frames)."
            )

        return {
            "mode": "Recorded Video",
            "source_name": source_name,
            "frames_analyzed": analyzed_count,
            "video_bytes": output_path.read_bytes(),
            "last_result": last_result,
            "hog_people_count": None,
            "monitor": monitor,
            "track_summary": track_history.summary_rows() if track_history is not None else [],
            "truncated_warning": truncated_warning,
        }


def run_live_webcam(camera_index: int, settings: dict[str, Any]) -> None:
    st.subheader("Live Webcam Surveillance")
    ctrl_col1, ctrl_col2 = st.columns([1, 1])
    start_clicked = ctrl_col1.button("Start Live Camera", type="primary", use_container_width=True)
    stop_clicked = ctrl_col2.button("Stop Camera", use_container_width=True)

    if start_clicked:
        st.session_state["webcam_running"] = True
    if stop_clicked:
        st.session_state["webcam_running"] = False

    if st.session_state.get("webcam_running", False):
        capture = cv2.VideoCapture(camera_index)
        if not capture.isOpened():
            st.session_state["webcam_running"] = False
            st.error(
                f"Could not open webcam index {camera_index}. "
                "Verify camera permissions or use the Browser Camera Snapshot below."
            )
        else:
            model = load_model(settings["weights"])
            components = _build_session_components(settings)
            monitor: SurveillanceMonitor = components["monitor"]
            track_history: TrackHistory | None = components["track_history"]

            frame_slot = st.empty()
            metrics_slot = st.empty()
            alert_slot = st.empty()
            frame_idx = 0
            max_live_frames = int(settings["max_frames"])

            try:
                while st.session_state.get("webcam_running", False) and frame_idx < max_live_frames:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    result = process_frame(
                        frame,
                        model=model,
                        confidence=settings["confidence"],
                        cascade=components["cascade"],
                        motion_subtractor=components["motion_subtractor"],
                        enable_ocr=settings["ocr"] and (frame_idx % 20 == 0),
                        max_width=settings["max_width"],
                        tracking_mode=components["track_mode"],
                        centroid_tracker=components["centroid_tracker"],
                        opencv_tracker=components["opencv_tracker"],
                        track_history=track_history,
                        optical_flow=components["optical_flow"],
                        target_classes=settings["target_classes"],
                        min_motion_area=settings["min_motion_area"],
                        draw_trajectories=settings["draw_trajectories"],
                        include_visuals=(frame_idx % 10 == 0),
                    )
                    wall_ts = datetime.now().strftime("%H:%M:%S")
                    monitor.update(frame_index=frame_idx, result=result, wall_timestamp=wall_ts)

                    frame_slot.image(
                        cv2.cvtColor(result["annotated"], cv2.COLOR_BGR2RGB),
                        caption=f"Live Webcam | Frame {frame_idx + 1} | {wall_ts}",
                        use_container_width=True,
                    )
                    with metrics_slot.container():
                        c1, c2, c3, c4 = st.columns(4)
                        c1.metric("Objects in Frame", len(result["detections"]))
                        c2.metric("Faces", result["face_count"])
                        c3.metric("Motion Regions", result["motion_count"])
                        c4.metric("Events Logged", len(monitor.events))

                    if monitor.events:
                        latest = monitor.events[-1]
                        alert_slot.warning(f"[{latest['timestamp']}] {latest['event_type']}: {latest['message']}")

                    st.session_state["last_analysis"] = {
                        "mode": "Live Webcam",
                        "source_name": f"Webcam #{camera_index}",
                        "frames_analyzed": frame_idx + 1,
                        "video_bytes": None,
                        "last_result": result,
                        "hog_people_count": None,
                        "monitor": monitor,
                        "track_summary": track_history.summary_rows() if track_history is not None else [],
                        "truncated_warning": None,
                    }
                    frame_idx += 1
            finally:
                capture.release()
                st.session_state["webcam_running"] = False

    with st.expander("Or capture a browser camera snapshot"):
        cam_photo = st.camera_input("Take a snapshot for surveillance analysis")
        if cam_photo is not None and st.button("Analyze Camera Snapshot"):
            st.session_state["last_analysis"] = analyze_image(
                cam_photo.getvalue(),
                "browser-camera-snapshot.jpg",
                settings,
            )


def render_dashboard(analysis: dict[str, Any]) -> None:
    monitor: SurveillanceMonitor = analysis["monitor"]
    last_result: dict[str, Any] = analysis["last_result"]
    detections_df = monitor.detections_dataframe()
    events_df = monitor.events_dataframe()
    timeline_df = monitor.timeline_dataframe()

    counts: dict[str, int] = {}
    for det in monitor.detections:
        label = str(det["label"])
        counts[label] = counts.get(label, 0) + 1

    people_total = counts.get("person", 0)
    vehicles_total = sum(counts.get(cls_name, 0) for cls_name in VEHICLE_CLASSES)
    total_faces = int(timeline_df["faces"].sum()) if not timeline_df.empty else 0
    motion_alerts = int((events_df["event_type"] == "Motion Alert").sum()) if not events_df.empty else 0

    if analysis.get("truncated_warning"):
        st.warning(analysis["truncated_warning"])

    tabs = st.tabs(
        [
            "Overview",
            "Live Surveillance",
            "Image Processing & Segmentation",
            "Object & Face Detection",
            "Motion & Tracking",
            "OCR Results",
            "Events, Snapshots & Reports",
        ]
    )

    with tabs[0]:
        k1, k2, k3, k4, k5, k6 = st.columns(6)
        k1.metric("Total Detections", len(monitor.detections))
        k2.metric("People", people_total)
        k3.metric("Vehicles", vehicles_total)
        k4.metric("Unique Track IDs", len(monitor.seen_tracks))
        k5.metric("Faces (Haar)", total_faces)
        k6.metric("Motion Alerts", motion_alerts)

        st.caption(
            f"Source: `{analysis['source_name']}` · Mode: **{analysis['mode']}** · "
            f"Frames analyzed: **{analysis['frames_analyzed']}**"
        )
        if counts:
            st.caption("Class breakdown: " + " · ".join(f"{name}: {val}" for name, val in sorted(counts.items())))

        chart_col1, chart_col2 = st.columns(2)
        with chart_col1:
            fig_classes = _plot_class_counts(detections_df)
            if fig_classes is not None:
                st.pyplot(fig_classes)
                plt.close(fig_classes)
            else:
                st.info("No object classes detected to plot.")
        with chart_col2:
            fig_timeline = _plot_timeline(timeline_df)
            if fig_timeline is not None:
                st.pyplot(fig_timeline)
                plt.close(fig_timeline)
            else:
                st.info("Timeline chart appears when multiple video/webcam frames are analyzed.")

    with tabs[1]:
        st.subheader("Annotated Surveillance Output")
        if analysis["video_bytes"] is not None:
            st.video(analysis["video_bytes"])
        else:
            st.image(
                cv2.cvtColor(last_result["annotated"], cv2.COLOR_BGR2RGB),
                caption="Annotated detection, face, motion, and monitored-zone overlay",
                use_container_width=True,
            )

        if not events_df.empty:
            st.markdown("**Recent Smart Alerts**")
            st.dataframe(events_df.tail(8), use_container_width=True, hide_index=True)

    with tabs[2]:
        st.subheader("Image Processing, Segmentation & HOG Features")
        r1c1, r1c2, r1c3 = st.columns(3)
        r1c1.image(
            cv2.cvtColor(last_result["original"], cv2.COLOR_BGR2RGB),
            caption="Resized Input",
            use_container_width=True,
        )
        r1c2.image(
            last_result["enhanced"],
            caption="Grayscale + CLAHE Enhanced",
            clamp=True,
            use_container_width=True,
        )
        r1c3.image(
            last_result["edges"],
            caption="Canny Edge Detection",
            clamp=True,
            use_container_width=True,
        )

        r2c1, r2c2, r2c3 = st.columns(3)
        r2c1.image(
            last_result["threshold"],
            caption="Otsu Thresholding",
            clamp=True,
            use_container_width=True,
        )
        r2c2.image(
            cv2.cvtColor(last_result["segmentation_overlay"], cv2.COLOR_BGR2RGB),
            caption="Contour Boundary Segmentation",
            use_container_width=True,
        )
        if last_result.get("hog_vis") is not None:
            r2c3.image(
                cv2.cvtColor(last_result["hog_vis"], cv2.COLOR_BGR2RGB),
                caption="HOG Gradient Orientation Visualization",
                use_container_width=True,
            )

        m1, m2, m3 = st.columns(3)
        m1.metric("HOG Descriptor Dimension", f"{last_result['hog_dim']:,}")
        m2.metric("HOG Feature Vector L2 Norm", f"{last_result['hog_magnitude']:.2f}")
        if analysis.get("hog_people_count") is not None:
            m3.metric("HOG+SVM Pedestrians", analysis["hog_people_count"])

    with tabs[3]:
        st.subheader("YOLO Object Detection & Haar Cascade Faces")
        det_col1, det_col2 = st.columns([3, 2])
        with det_col1:
            if detections_df.empty:
                st.info("No YOLO object detections recorded.")
            else:
                selected_classes = st.multiselect(
                    "Filter classes",
                    sorted(detections_df["label"].unique().tolist()),
                    default=sorted(detections_df["label"].unique().tolist()),
                )
                filtered = detections_df[detections_df["label"].isin(selected_classes)]
                st.dataframe(filtered, use_container_width=True, hide_index=True)
        with det_col2:
            fig_conf = _plot_confidence_hist(detections_df)
            if fig_conf is not None:
                st.pyplot(fig_conf)
                plt.close(fig_conf)

        st.markdown("**Haar Cascade Face Detections (Latest Frame)**")
        face_crops = last_result.get("face_crops", [])
        if face_crops:
            face_cols = st.columns(min(6, len(face_crops)))
            for idx, crop in enumerate(face_crops[:6]):
                face_cols[idx].image(
                    cv2.cvtColor(crop, cv2.COLOR_BGR2RGB),
                    caption=f"Face #{idx + 1}",
                    use_container_width=True,
                )
        else:
            st.caption("No faces cropped in the latest analyzed frame.")

    with tabs[4]:
        st.subheader("Motion Analysis & Object Tracking")
        m_col1, m_col2 = st.columns(2)
        with m_col1:
            if last_result.get("motion_mask") is not None:
                st.image(
                    last_result["motion_mask"],
                    caption=f"MOG2 Foreground Motion Mask (regions={last_result['motion_count']})",
                    clamp=True,
                    use_container_width=True,
                )
            else:
                st.info("MOG2 Background Subtraction was disabled for this run.")
        with m_col2:
            if last_result.get("flow_vis") is not None:
                st.image(
                    cv2.cvtColor(last_result["flow_vis"], cv2.COLOR_BGR2RGB),
                    caption=(
                        f"Farneback Optical Flow (mean={last_result['flow_mean']:.2f}, "
                        f"max={last_result['flow_max']:.2f})"
                    ),
                    use_container_width=True,
                )
            else:
                st.info("Optical Flow requires consecutive frames (Video / Webcam) and must be enabled.")

        st.markdown("**Tracked Object Trajectories & Movement Analysis**")
        track_summary = analysis.get("track_summary", [])
        if track_summary:
            st.dataframe(pd.DataFrame(track_summary), use_container_width=True, hide_index=True)
        else:
            st.caption("No multi-frame tracking IDs recorded (run Video or Live Webcam with tracking enabled).")

    with tabs[5]:
        st.subheader("Tesseract OCR Text Extraction")
        if monitor.ocr_logs:
            st.dataframe(pd.DataFrame(monitor.ocr_logs), use_container_width=True, hide_index=True)
        else:
            st.info("No OCR text was extracted during this run (enable OCR in the sidebar if text is visible).")

        if last_result.get("ocr_preview") is not None:
            st.image(
                cv2.cvtColor(last_result["ocr_preview"], cv2.COLOR_BGR2RGB),
                caption="OCR Preprocessed Frame with Word Bounding Boxes",
                use_container_width=True,
            )

    with tabs[6]:
        st.subheader("Smart Event Detection, Snapshots & Downloadable Reports")
        if events_df.empty:
            st.info("No smart events were triggered in this run.")
        else:
            st.dataframe(events_df, use_container_width=True, hide_index=True)

        if monitor.snapshots:
            st.markdown("**Captured Event Snapshots**")
            snap_cols = st.columns(3)
            for idx, snap in enumerate(monitor.snapshots):
                snap_cols[idx % 3].image(
                    snap["image_rgb"],
                    caption=snap["caption"],
                    use_container_width=True,
                )

        st.markdown("**Export Surveillance Data & Reports**")
        dl1, dl2, dl3, dl4 = st.columns(4)
        dl1.download_button(
            "Detection History (CSV)",
            detections_df.to_csv(index=False).encode("utf-8"),
            file_name="surveillance_detections.csv",
            mime="text/csv",
            use_container_width=True,
        )
        dl2.download_button(
            "Event & Alert Log (CSV)",
            events_df.to_csv(index=False).encode("utf-8"),
            file_name="surveillance_events.csv",
            mime="text/csv",
            use_container_width=True,
        )
        summary_dict = monitor.build_summary_report(analysis["source_name"], analysis["mode"])
        dl3.download_button(
            "Summary Report (JSON)",
            serialize_report_json(summary_dict),
            file_name="surveillance_report.json",
            mime="application/json",
            use_container_width=True,
        )
        dl4.download_button(
            "Full Report (Markdown)",
            monitor.build_markdown_report(analysis["source_name"], analysis["mode"]).encode("utf-8"),
            file_name="surveillance_report.md",
            mime="text/markdown",
            use_container_width=True,
        )


def main() -> None:
    st.title("AI-Powered Smart Surveillance & Object Detection System")
    st.caption(
        "Integrated Computer Vision application combining OpenCV preprocessing, Canny & Otsu segmentation, "
        "HOG features, Haar Cascade face detection, YOLO object detection, MOG2 & Optical Flow motion analysis, "
        "object tracking with trajectories, Tesseract OCR, and Smart Event alerts."
    )

    tesseract_ready, tesseract_msg = check_tesseract_status()
    cv_trackers = get_available_opencv_trackers()
    tracking_options = ["YOLO Tracker", "Centroid / IoU Tracker"] + [f"OpenCV {t}" for t in cv_trackers] + ["Off"]

    with st.sidebar:
        st.header("1. Input Source")
        input_mode = st.radio(
            "Surveillance Input",
            ("Upload Image", "Upload Video / CCTV", "Live Webcam"),
        )

        st.header("2. Detection & Tracking")
        weights = st.selectbox("YOLO Model", ("yolov8n.pt", "yolo11n.pt", "yolov8s.pt"))
        confidence = st.slider("Detection Confidence", 0.1, 0.9, 0.35, 0.05)
        class_scope = st.selectbox(
            "Target Classes",
            ("All COCO Classes", "Surveillance Focus (People & Vehicles)"),
        )
        tracking_label = st.selectbox("Object Tracking Method", tracking_options)
        draw_trajectories = st.checkbox("Draw Object Trajectories", value=True)

        st.header("3. CV & Surveillance Modules")
        max_width = st.slider("Max Processing Width (px)", 320, 1280, 960, 64)
        faces_enabled = st.checkbox("Haar Cascade Face Detection", value=True)
        motion_mode = st.selectbox(
            "Motion Detection",
            (
                "MOG2 + Optical Flow",
                "MOG2 Background Subtraction",
                "Optical Flow (Farneback)",
                "Off",
            ),
        )
        min_motion_area = st.slider("Min Motion Contour Area (px)", 200, 3000, 700, 100)
        ocr_enabled = st.checkbox("Tesseract OCR", value=False, disabled=not tesseract_ready)
        if tesseract_ready:
            st.caption(f"OCR status: {tesseract_msg}")
        else:
            st.caption(f"OCR unavailable: {tesseract_msg}")

        st.header("4. Monitored Zone & Alerts")
        zone_enabled = st.checkbox("Enable Monitored Zone (ROI)", value=True)
        zone = None
        if zone_enabled:
            zx1, zx2 = st.slider("Zone X range (%)", 0, 100, (15, 85))
            zy1, zy2 = st.slider("Zone Y range (%)", 0, 100, (15, 90))
            zone = MonitoredZone(zx1 / 100.0, zy1 / 100.0, zx2 / 100.0, zy2 / 100.0)
        motion_alert_regions = st.number_input("Motion Alert Threshold (regions)", 1, 20, 1)
        flow_alert_threshold = st.slider("Optical Flow Alert Threshold", 0.3, 5.0, 1.2, 0.1)

        st.header("5. Video / Live Limits")
        max_frames = st.number_input("Max Frames to Analyze", 10, 10000, 450, 50)
        frame_stride = st.number_input("Frame Stride (1 = every frame)", 1, 10, 1, 1)
        camera_index = st.number_input("Webcam Index", 0, 5, 0, 1)

    settings: dict[str, Any] = {
        "weights": weights,
        "confidence": float(confidence),
        "target_classes": SURVEILLANCE_CLASSES if class_scope.startswith("Surveillance") else None,
        "tracking_label": tracking_label,
        "draw_trajectories": draw_trajectories,
        "max_width": int(max_width),
        "faces": faces_enabled,
        "motion_mode": motion_mode,
        "min_motion_area": int(min_motion_area),
        "ocr": ocr_enabled and tesseract_ready,
        "zone": zone,
        "motion_alert_regions": int(motion_alert_regions),
        "flow_alert_threshold": float(flow_alert_threshold),
        "max_frames": int(max_frames),
        "frame_stride": int(frame_stride),
    }

    if input_mode == "Upload Image":
        uploaded = st.file_uploader("Choose an image", type=("jpg", "jpeg", "png", "bmp"))
        if uploaded is not None and st.button("Analyze Image", type="primary"):
            try:
                st.session_state["last_analysis"] = analyze_image(
                    uploaded.getvalue(),
                    uploaded.name,
                    settings,
                )
            except (OSError, RuntimeError, ValueError, ImportError) as exc:
                st.error(f"Analysis failed: {exc}")

    elif input_mode == "Upload Video / CCTV":
        uploaded = st.file_uploader("Choose a CCTV or video file", type=("mp4", "avi", "mov", "mkv"))
        if uploaded is not None and st.button("Analyze Video", type="primary"):
            try:
                st.session_state["last_analysis"] = analyze_video(
                    uploaded.getvalue(),
                    uploaded.name,
                    settings,
                )
            except (OSError, RuntimeError, ValueError, ImportError) as exc:
                st.error(f"Video analysis failed: {exc}")

    else:
        run_live_webcam(int(camera_index), settings)

    last_analysis = st.session_state.get("last_analysis")
    if last_analysis is not None:
        st.divider()
        render_dashboard(last_analysis)
    elif input_mode != "Live Webcam":
        st.info("Upload an image or video above and click **Analyze** to launch the surveillance pipeline.")


if __name__ == "__main__":
    main()
