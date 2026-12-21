
import cv2
import numpy as np
import sys
import time
import torch
from pathlib import Path
from ultralytics import YOLO

# ==========================================
# PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    ROOT / "runs" / "yolo11n_baseline" /
    "weights" / "best.pt"
)

CALIB_PATH = (
    ROOT / "results" / "camera_calibration" /
    "camera_params.npz"
)

# ==========================================
# IMPORT DISTANCE ESTIMATOR
# ==========================================

sys.path.insert(0, str(Path(__file__).parent))

from distance_estimator import estimate_distance

# ==========================================
# CONFIGURATION
# ==========================================

CAMERA_INDEX = 0

CONFIDENCE = 0.60
IOU_THRESHOLD = 0.50
IMAGE_SIZE = 640
MAX_DETECTIONS = 10

FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

LOG_INTERVAL = 30

# ==========================================
# GPU CONFIGURATION
# ==========================================

if torch.cuda.is_available():

    DEVICE = 0

    print("\nGPU detected:")
    print(torch.cuda.get_device_name(0))
    print("Inference device: CUDA")
    print("Precision: FP32")

else:

    DEVICE = "cpu"

    print("\nWARNING: CUDA unavailable.")
    print("Running inference on CPU.")

# ==========================================
# CHECK REQUIRED FILES
# ==========================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"YOLO model not found: {MODEL_PATH}"
    )

if not CALIB_PATH.exists():
    raise FileNotFoundError(
        f"Camera calibration not found: {CALIB_PATH}"
    )

# ==========================================
# LOAD YOLO MODEL
# ==========================================

print("\n" + "=" * 55)
print("YOLO11n MONOCULAR DISTANCE ESTIMATION")
print("=" * 55)

print("\nLoading YOLO11n...")

model = YOLO(str(MODEL_PATH))

print("Model loaded successfully.")

# ==========================================
# LOAD CAMERA CALIBRATION
# ==========================================

print("\nLoading camera calibration...")

calib = np.load(str(CALIB_PATH))

camera_matrix = calib["camera_matrix"].astype(
    np.float64
)

dist_coeffs = calib["dist_coeffs"].astype(
    np.float64
)

calib_width = int(calib["image_width"])
calib_height = int(calib["image_height"])

print(
    "Calibration resolution:",
    calib_width,
    "x",
    calib_height
)

# ==========================================
# START WEBCAM
# ==========================================

cap = cv2.VideoCapture(
    CAMERA_INDEX,
    cv2.CAP_DSHOW
)

cap.set(
    cv2.CAP_PROP_FRAME_WIDTH,
    FRAME_WIDTH
)

cap.set(
    cv2.CAP_PROP_FRAME_HEIGHT,
    FRAME_HEIGHT
)

cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not cap.isOpened():
    raise RuntimeError(
        "Cannot open laptop webcam."
    )

ret, test_frame = cap.read()

if not ret:
    cap.release()
    raise RuntimeError(
        "Cannot read webcam."
    )

frame_height, frame_width = test_frame.shape[:2]

# ==========================================
# SCALE CAMERA INTRINSICS
# ==========================================

sx = frame_width / calib_width
sy = frame_height / calib_height

K = camera_matrix.copy()

K[0, 0] *= sx
K[1, 1] *= sy
K[0, 2] *= sx
K[1, 2] *= sy

# ==========================================
# INITIALIZE NEW CAMERA MATRIX
# ==========================================

new_camera_matrix, roi = (
    cv2.getOptimalNewCameraMatrix(
        K,
        dist_coeffs,
        (frame_width, frame_height),
        0.5,
        (frame_width, frame_height)
    )
)

focal_y = float(new_camera_matrix[1, 1])

print("\nCamera initialized successfully.")

print(
    "Actual resolution:",
    frame_width,
    "x",
    frame_height
)

print("Original focal Y:", K[1, 1])
print("New focal Y:", focal_y)

# ==========================================
# CAMERA UNDISTORTION MAPS
# ==========================================

map_x, map_y = cv2.initUndistortRectifyMap(
    K,
    dist_coeffs,
    None,
    new_camera_matrix,
    (frame_width, frame_height),
    cv2.CV_32FC1
)

# ==========================================
# MODEL WARM-UP
# ==========================================

print("\nWarming up YOLO model...")

for _ in range(3):

    model.predict(
        source=test_frame,
        conf=CONFIDENCE,
        iou=IOU_THRESHOLD,
        imgsz=IMAGE_SIZE,
        max_det=MAX_DETECTIONS,
        device=DEVICE,
        verbose=False
    )

print("Model warm-up complete.")

# ==========================================
# LIVE DETECTION
# ==========================================

print("\n" + "=" * 55)
print("LIVE DETECTION STARTED")
print("=" * 55)

print("Device:", DEVICE)
print("Confidence threshold:", CONFIDENCE)
print("Image size:", IMAGE_SIZE)
print("Camera resolution:", frame_width, "x", frame_height)

print("\nTEST 1: Keep your room wall empty.")
print("TEST 2: Display a stop sign on your phone.")
print("TEST 3: Display a barrier on your phone.")
print("Press Q to exit.")

print("=" * 55)

frame_count = 0

fps = 0.0
previous_time = time.perf_counter()

# ==========================================
# MAIN LOOP
# ==========================================

while True:

    ret, frame = cap.read()

    if not ret:
        print("Camera frame unavailable.")
        break

    frame_count += 1

    # ======================================
    # UNDISTORT FRAME
    # ======================================

    frame = cv2.remap(
        frame,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR
    )

    # ======================================
    # YOLO INFERENCE
    # ======================================

    results = model.predict(
        source=frame,
        conf=CONFIDENCE,
        iou=IOU_THRESHOLD,
        imgsz=IMAGE_SIZE,
        max_det=MAX_DETECTIONS,
        device=DEVICE,
        verbose=False
    )

    detection_count = 0

    # ======================================
    # PROCESS DETECTIONS
    # ======================================

    for result in results:

        boxes = result.boxes

        if boxes is None or len(boxes) == 0:
            continue

        # Transfer arrays to CPU once per frame.

        xyxy = (
            boxes.xyxy
            .cpu()
            .numpy()
            .astype(int)
        )

        classes = (
            boxes.cls
            .cpu()
            .numpy()
            .astype(int)
        )

        confidences = (
            boxes.conf
            .cpu()
            .numpy()
        )

        for (x1, y1, x2, y2), class_id, confidence in zip(
            xyxy,
            classes,
            confidences
        ):

            class_name = model.names[class_id]

            bbox_height = y2 - y1

            detection_count += 1

            # ==================================
            # DISTANCE ESTIMATION
            # ==================================

            distance = estimate_distance(
                class_name,
                bbox_height,
                focal_y
            )

            # ==================================
            # DRAW BOUNDING BOX
            # ==================================

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            # ==================================
            # LABEL
            # ==================================

            if distance is not None:

                label = (
                    f"{class_name}: "
                    f"{distance:.2f} m"
                )

            else:

                label = (
                    f"{class_name}: "
                    "No distance"
                )

            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 12, 25)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Confidence: {confidence:.2f}",
                (x1, min(y2 + 22, frame_height - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 0),
                1
            )

            # ==================================
            # TERMINAL LOGGING
            # ==================================

            if frame_count % LOG_INTERVAL == 0:

                if distance is not None:

                    print(
                        f"[DETECTION] {class_name} | "
                        f"Confidence: {confidence:.3f} | "
                        f"BBox height: {bbox_height}px | "
                        f"Distance: {distance:.2f}m"
                    )

                else:

                    print(
                        f"[DETECTION] {class_name} | "
                        f"Confidence: {confidence:.3f} | "
                        "Distance: Not calibrated"
                    )

    # ======================================
    # FPS CALCULATION
    # ======================================

    current_time = time.perf_counter()

    elapsed = current_time - previous_time

    if elapsed > 0:

        current_fps = 1.0 / elapsed

        if fps == 0:
            fps = current_fps
        else:
            fps = (
                0.9 * fps +
                0.1 * current_fps
            )

    previous_time = current_time

    # ======================================
    # STATUS DISPLAY
    # ======================================

    if detection_count == 0:

        status = "NO OBJECT DETECTED"

    else:

        status = f"DETECTIONS: {detection_count}"

    cv2.putText(
        frame,
        status,
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"FPS: {fps:.1f} | Device: {DEVICE}",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    # ======================================
    # DISPLAY
    # ======================================

    cv2.imshow(
        "YOLO11n - Live Distance Estimation",
        frame
    )

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

# ==========================================
# CLEANUP
# ==========================================

cap.release()
cv2.destroyAllWindows()

print("\n" + "=" * 55)
print("LIVE DETECTION STOPPED")
print("=" * 55)
