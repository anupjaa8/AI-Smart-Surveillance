# AI-Powered Smart Surveillance and Object Detection System

An integrated Computer Vision application built with **Python, OpenCV, Ultralytics YOLO, Tesseract OCR, and Streamlit**. All image processing, segmentation, feature extraction, detection, motion analysis, object tracking, OCR, and smart alerting modules run together in a single interactive dashboard.

## Project Screenshots

### Dashboard
![Dashboard](dashboard.png)

### Uploading
![Uploading](uploading.png)

### Analyzing
![Analyzing](analyzing.png)

### Face Detection
![Face detection](face_detection.png)

### Motion Detection
![Motion Detection](motion_detection.png)

### Object Tracking
![Object Tracking](object_tracking.png)

## System Architecture

```text
Input (Image / Recorded CCTV Video / Live Webcam)
  │
  ▼
Image Preprocessing (OpenCV + NumPy)
  └─ Aspect-ratio resize • Grayscale • CLAHE contrast enhancement • Gaussian smoothing
  │
  ├─► Image Segmentation & Features: Canny Edges • Otsu Thresholding • Contours • HOG Visualization
  ├─► Face Detection: OpenCV Haar Cascade (Viola-Jones)
  ├─► Object Detection & Tracking: Ultralytics YOLO + Centroid/IoU + OpenCV Trackers + Trajectories
  ├─► Motion Analysis: MOG2 Background Subtraction + Farneback Dense Optical Flow
  └─► Text Recognition: Tesseract OCR (pytesseract)
  │
  ▼
Smart Event Engine & Surveillance Dashboard (Streamlit)
  └─ Monitored Zone (ROI) Intrusion Alerts • Snapshots • Timestamps • CSV / JSON / Markdown Reports
```

## Module Summary

| Module | Technology / Algorithm | Implementation |
| --- | --- | --- |
| Image Processing | OpenCV, NumPy | `prepare_frame_stages()` in `vision.py` (Resize, Grayscale, CLAHE, Blur) |
| Image Segmentation | Canny, Otsu, Adaptive Threshold | `prepare_frame_stages()` in `vision.py` |
| Feature Extraction | HOG Descriptor + Gradient Visual | `render_hog_visualization()`, `detect_hog_people()` in `vision.py` |
| Face Detection | Haar Cascade (`haarcascade_frontalface_default.xml`) | `load_face_cascade()`, `process_frame()` in `vision.py` |
| Object Detection | Ultralytics YOLO (`yolov8n.pt`, `yolo11n.pt`, `yolov8s.pt`) | `process_frame()` in `vision.py` |
| Motion Detection | MOG2 Background Subtraction + Farneback Optical Flow | `create_motion_subtractor()`, `OpticalFlowAnalyzer` in `vision.py` |
| Object Tracking | YOLO Tracker, Centroid/IoU Tracker, OpenCV (`CSRT`/`KCF`/`MIL`) + Trajectories | `CentroidTracker`, `OpenCVSingleTracker`, `TrackHistory` in `vision.py` |
| OCR | Tesseract OCR (`pytesseract`) | `extract_ocr_details()` in `vision.py` |
| Smart Events & Reports | Monitored ROI Zone, Alerts, Snapshots, CSV/JSON/MD | `MonitoredZone`, `SurveillanceMonitor` in `events.py` |
| Dashboard | Streamlit + Matplotlib | `app.py` |

## Setup & Run (Windows PowerShell)

1. Create and activate a virtual environment (or use your Python 3.10+ environment):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

> **Optional (for OpenCV CSRT/KCF trackers):** `opencv-python` includes `TrackerMIL` by default. If you specifically want `CSRT` and `KCF`, replace `opencv-python` with `opencv-contrib-python` in your environment.

2. **Optional OCR Setup (Tesseract):**
   - Install Tesseract OCR for Windows (typically into `C:\Program Files\Tesseract-OCR\tesseract.exe`).
   - `vision.py` automatically checks `PATH` and standard Windows installation folders.

3. **Run unit tests:**

```powershell
python -m unittest test_vision.py -v
```

4. **Launch the Streamlit dashboard:**

```powershell
streamlit run app.py
```

## Dashboard Sections

- **Overview:** KPI cards (Total Detections, People, Vehicles, Unique Track IDs, Faces, Motion Alerts), class distribution chart, and frame activity timeline.
- **Live Surveillance:** Annotated image, processed video playback, or live webcam feed with Monitored Zone overlay and recent alerts.
- **Image Processing & Segmentation:** Resized frame, CLAHE grayscale, Canny edges, Otsu thresholding, contour boundary overlay, and HOG gradient orientation visualization.
- **Object & Face Detection:** Filterable detections table, confidence histogram, and Haar Cascade face crop gallery.
- **Motion & Tracking:** MOG2 motion mask, Farneback Optical Flow HSV visualization, and per-track speed/distance movement table.
- **OCR Results:** Extracted text log with timestamps and word bounding-box preview.
- **Events, Snapshots & Reports:** Smart Event log, auto-captured event snapshots, and downloadable CSV, JSON, and Markdown surveillance reports.

## Viva Preparation Quick Notes

- **Image Processing vs. Segmentation:** Image processing transforms pixel appearance (resizing, grayscale, CLAHE enhancement), while segmentation partitions the image into meaningful boundaries or foreground/background regions (Canny edges, Otsu thresholding, contours).
- **Canny Edge Detection:** Noise reduction (Gaussian blur) → Intensity gradients (Sobel) → Non-maximum suppression → Double thresholding & hysteresis edge tracking.
- **HOG (Histogram of Oriented Gradients):** Divides an image into cells, computes gradient magnitudes and orientations, histograms them into orientation bins, and normalizes across blocks to capture local shape/edge structure.
- **Haar Cascade (Viola-Jones) vs. YOLO:** Haar Cascade uses Haar-like features, integral images, AdaBoost, and a cascade of weak classifiers (fast for classical frontal faces, sensitive to pose/lighting). YOLO is a single-shot CNN/deep detector predicting bounding boxes and multi-class probabilities in one forward pass.
- **Background Subtraction vs. Optical Flow:** MOG2 models per-pixel background intensity mixtures to isolate foreground motion; Farneback Optical Flow estimates dense 2D pixel velocity vectors `(dx, dy)` between consecutive frames.
- **Object Detection vs. Tracking:** Detection finds objects independently in each frame; tracking associates detections across frames with persistent IDs (`track_id`), trajectories, and motion speed.
